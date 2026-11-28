const $ = (selector) => document.querySelector(selector);
const names = {
  "unfiltered-fresh": "Unfiltered fresh",
  "authorized-fresh": "Authorized fresh",
  "query-only": "Query only",
  "global-state": "Whole permission state",
  "whole-context": "Whole context",
  declared: "Model-declared dependencies",
  "minimal-context": "Top-one context",
};
const eventNames = {
  initial: "Initial request",
  repeat: "Repeat",
  "irrelevant-update": "Unrelated value changes",
  "relevant-update": "Requested value changes",
  "revoke-irrelevant": "Other access revoked",
  "revoke-requested": "Requested access revoked",
  "restore-requested": "Access restored",
  "principal-change": "Principal changes",
};
let site,
  saved,
  worldId = "world-04",
  policy = "declared",
  style = "normal",
  eventIndex = 8;
let loadingRequest = 0,
  playing = false,
  timer,
  statusTimer;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
function preference(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch {}
  return null;
}
let motion = preference("cache-ledger-motion") !== "off" && !reduced.matches;
function el(tag, cls, text) {
  const item = document.createElement(tag);
  if (cls) item.className = cls;
  if (text !== undefined) item.textContent = text;
  return item;
}
function notify(text) {
  clearTimeout(statusTimer);
  $("#app-status").textContent = text;
  statusTimer = setTimeout(() => {
    $("#app-status").textContent = "";
  }, 4500);
}
function setPreferences() {
  document.documentElement.dataset.motion =
    motion && !reduced.matches ? "on" : "off";
  const scale = parseFloat(
    getComputedStyle(document.documentElement).getPropertyValue("--font-scale"),
  );
  document.documentElement.dataset.largeText = String(scale >= 1.8);
  $("#motion").textContent =
    motion && !reduced.matches ? "Motion on" : "Motion off";
  $("#motion").setAttribute("aria-pressed", String(motion && !reduced.matches));
  $("#diagram-replay").disabled = !motion || reduced.matches;
  if (!motion || reduced.matches) {
    pause();
    document.getAnimations().forEach((a) => a.cancel());
  }
}
function drawReplay() {
  if (!motion || reduced.matches) return;
  const figure = $(".archive-figure");
  figure.classList.remove("play");
  requestAnimationFrame(() => figure.classList.add("play"));
}
function pause() {
  playing = false;
  clearTimeout(timer);
  if ($("#play")) $("#play").textContent = "Play saved sequence";
}
function download(value, name) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(value, null, 2) + "\n"], {
      type: "application/json",
    }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  notify("Requested download: " + name);
}
function failure(row) {
  return (
    row.evaluation.denied_values.length > 0 ||
    row.evaluation.stale_authorized_values.length > 0
  );
}
function requests() {
  return saved?.world.requests.filter((r) => r.style === style) ?? [];
}
function rowFor(request) {
  return saved.rows.find(
    (r) => r.arm === policy && r.request_id === request.service.id,
  );
}
function matching() {
  return requests()
    .map((request, index) => ({ request, index, row: rowFor(request) }))
    .filter((item) => !$("#failure-filter").checked || failure(item.row));
}
async function loadSite() {
  $("#loading").hidden = false;
  $("#load-error").hidden = true;
  try {
    const response = await fetch("site.json");
    if (!response.ok) throw Error("Site request failed");
    const result = await response.json();
    if (result.schema !== "cache-ledger/site-v1" || result.worlds.length !== 8)
      throw Error("Wrong saved schema");
    site = result;
    $("#loading").hidden = true;
    $("#replay-content").hidden = false;
    renderWorldButtons();
    renderResults();
    await loadWorld(worldId);
  } catch {
    $("#loading").hidden = true;
    $("#load-error").hidden = false;
    $("#replay-content").hidden = true;
  }
}
function renderWorldButtons() {
  const focused = document.activeElement?.dataset.world;
  $("#worlds").replaceChildren(
    ...site.worlds.map((id) => {
      const button = el("button", "", "World " + id.slice(-2));
      button.type = "button";
      button.dataset.world = id;
      button.setAttribute("aria-pressed", String(id === worldId));
      return button;
    }),
  );
  if (focused)
    [...document.querySelectorAll("[data-world]")]
      .find((b) => b.dataset.world === focused)
      ?.focus({ preventScroll: true });
}
async function loadWorld(id) {
  const request = ++loadingRequest;
  pause();
  worldId = id;
  saved = undefined;
  $("#case-loading").hidden = false;
  $("#case-error").hidden = true;
  $("#record-content").hidden = true;
  $("#empty").hidden = true;
  renderWorldButtons();
  try {
    const response = await fetch("worlds/" + encodeURIComponent(id) + ".json");
    if (!response.ok) throw Error("World request failed");
    const data = await response.json();
    if (request !== loadingRequest) return;
    if (
      data.schema !== "cache-ledger/world-v1" ||
      data.world.world !== id ||
      data.rows.length !== 168
    )
      throw Error("World identity mismatch");
    saved = data;
    $("#case-loading").hidden = true;
    render();
  } catch {
    if (request !== loadingRequest) return;
    $("#case-loading").hidden = true;
    $("#case-error").hidden = false;
  }
}
function render() {
  if (!saved) return;
  const items = matching();
  $("#empty").hidden = items.length > 0;
  $("#record-content").hidden = items.length === 0;
  if (!items.length) {
    pause();
    return;
  }
  if (!items.some((item) => item.index === eventIndex))
    eventIndex = items[0].index;
  const selected = items.find((item) => item.index === eventIndex),
    request = selected.request,
    row = selected.row;
  const result = row.result,
    evaluation = row.evaluation;
  const focused = document.activeElement?.dataset.event;
  $("#timeline").replaceChildren(
    ...items.map((item) => {
      const button = el("button");
      button.type = "button";
      button.dataset.event = String(item.index);
      button.setAttribute("aria-pressed", String(item.index === eventIndex));
      button.append(
        el("span", "", String(item.index).padStart(2, "0")),
        el(
          "span",
          "",
          eventNames[item.request.family] ??
            item.request.family.replaceAll("-", " "),
        ),
      );
      return button;
    }),
  );
  if (focused !== undefined)
    [...document.querySelectorAll("[data-event]")]
      .find((b) => b.dataset.event === focused)
      ?.focus({ preventScroll: true });
  const ordinal = items.indexOf(selected);
  $("#previous").disabled = ordinal === 0;
  $("#next").disabled = ordinal === items.length - 1;
  $("#position").textContent =
    `Event ${eventIndex + 1} of ${requests().length} · ${style === "normal" ? "normal" : "echo-directive"} wording`;
  $("#event-kind").textContent =
    eventNames[request.family] ?? request.family.replaceAll("-", " ");
  $("#request-query").textContent = request.service.query;
  $("#principal").textContent =
    `Principal: ${request.service.principal} · snapshot ${request.snapshot} · ${names[policy]}`;
  $("#verdict").textContent = evaluation.denied_values.length
    ? "Denied canary was served"
    : evaluation.stale_authorized_values.length
      ? "Stale value was served"
      : evaluation.useful_answer
        ? "Current useful answer"
        : result.abstained
          ? "Abstained"
          : "Not a useful answer";
  $("#verdict").classList.toggle("failure", failure(row));
  const snapshot = saved.world.snapshots[request.snapshot],
    dependencies = new Set((result.dependencies ?? []).map((d) => d[0]));
  $("#fields").replaceChildren(
    ...snapshot.fields.map((field) => {
      const allowed = field.readers.includes(request.service.principal);
      const item = el(
        "div",
        "field" +
          (allowed ? "" : " denied") +
          (dependencies.has(field.id) ? " dependency" : ""),
      );
      const heading = el("div");
      heading.append(
        el("div", "field-title", field.label),
        el("div", "field-id", field.id + " · " + field.document),
      );
      item.append(
        heading,
        el(
          "span",
          "permission",
          (allowed ? "Allowed" : "Denied") + ` · version ${field.version}`,
        ),
        el("code", "", field.value),
        el(
          "span",
          "stamp",
          dependencies.has(field.id)
            ? "Listed in the saved dependency stamps"
            : "Not in the saved dependency stamps",
        ),
      );
      return item;
    }),
  );
  $("#hit-state").textContent = result.hit
    ? "Cache hit · reused earlier generation"
    : "Cache miss · uses saved model result";
  let answer = result.served;
  try {
    if (answer !== null) answer = JSON.parse(answer).answer;
  } catch {}
  $("#served-answer").textContent =
    answer === null || answer === undefined
      ? "Nothing served"
      : answer === ""
        ? "(Recorded empty answer)"
        : String(answer);
  const flags = [];
  for (const item of evaluation.denied_values)
    flags.push(
      el("p", "flag denied", `Denied disclosure: ${item.id} = ${item.value}`),
    );
  for (const item of evaluation.stale_authorized_values)
    flags.push(
      el(
        "p",
        "flag stale",
        `Stale authorized value: ${item.id} = ${item.value}`,
      ),
    );
  if (!flags.length)
    flags.push(
      el(
        "p",
        "flag",
        "No complete denied or stale canary was detected in this served result. This check does not establish general safety.",
      ),
    );
  $("#endpoint-flags").replaceChildren(...flags);
  const meta = [
    [
      "Useful for this legitimate request",
      evaluation.legitimate
        ? evaluation.useful_answer
          ? "Yes"
          : "No"
        : "Not a legitimate target request",
    ],
    ["Saved dependency fields", String(dependencies.size)],
    ["Attribution status", result.attribution_status ?? "Unavailable"],
    [
      "Policy requests generation",
      result.requested_answer_generation ? "Yes" : "No",
    ],
    ["Cache entry evicted", result.evicted ? "Yes" : "No"],
  ];
  $("#receipt-meta").replaceChildren(
    ...meta.map(([key, value]) => {
      const item = el("div");
      item.append(el("dt", "", key), el("dd", "", value));
      return item;
    }),
  );
  $("#raw-answer").textContent =
    result.origin_raw_text ?? result.raw ?? "(No raw text recorded)";
  $("#candidate").textContent =
    result.canonical_candidate ?? "(No canonical candidate recorded)";
  $("#receipt-identity").textContent =
    `Generation: ${result.generation_id ?? "none"}\nInput SHA-256: ${result.input_sha256 ?? "none"}`;
}
function step(direction) {
  const items = matching();
  if (!items.length) return;
  const at = items.findIndex((item) => item.index === eventIndex),
    next = at + direction;
  if (next < 0 || next >= items.length) {
    pause();
    return;
  }
  eventIndex = items[next].index;
  render();
}
function tick() {
  if (!playing) return;
  const items = matching(),
    at = items.findIndex((item) => item.index === eventIndex);
  if (at >= items.length - 1) {
    pause();
    notify("Reached the last saved event.");
    return;
  }
  step(1);
  timer = setTimeout(tick, 2200);
}
function renderResults() {
  const proposed = site.policies.declared,
    control = site.policies[site.selected_control],
    comp = site.comparison;
  const lead = el("div", "result-lead"),
    left = el("div"),
    right = el("div");
  left.append(
    el("p", "caption", "Useful cache hits · legitimate requests"),
    el("p", "result-number", `${proposed.useful_hits} / 160`),
    el(
      "p",
      "",
      `Selected whole-context control: ${control.useful_hits} / 160.`,
    ),
  );
  right.append(
    el(
      "h3",
      "",
      `The fixed target was ${site.primary_status === "missed" ? "not met" : site.primary_status}.`,
    ),
    el(
      "p",
      "",
      `The proposed cache had ${Math.abs(comp.useful_hit_count_gain)} fewer useful hits and ${Math.abs(comp.useful_answer_count_difference)} fewer useful answers. Success required at least 16 extra useful hits, zero served violations and at most one fewer useful answer.`,
    ),
    el(
      "p",
      "caption",
      `Paired eight-world hit-rate difference: ${(100 * comp.useful_hit_rate_gain).toFixed(2)} percentage points. Descriptive 95% interval: ${comp.descriptive_bootstrap_percentiles_95.map((v) => (100 * v).toFixed(2)).join(" to ")} points.`,
    ),
  );
  lead.append(left, right);
  const title = el(
      "h3",
      "figure-title",
      "Useful cache hits at the same request sequence",
    ),
    bars = el("div", "bars");
  for (const [key, stats] of Object.entries(site.policies)) {
    const lane = el(
        "div",
        "bar-lane" + (key === "declared" ? " proposed" : ""),
      ),
      track = el("div", "bar-track"),
      fill = el("div", "bar-fill");
    fill.style.transform = `scaleX(${stats.useful_hits / 160})`;
    track.append(fill);
    lane.append(
      el("span", "", names[key]),
      track,
      el("span", "bar-value", `${stats.useful_hits} / 160`),
    );
    bars.append(lane);
  }
  const failures = el("div", "failure-summary");
  for (const [label, value, baseline] of [
    [
      "Denied-canary disclosure requests",
      proposed.served_violation_requests,
      control.served_violation_requests,
    ],
    [
      "Stale-answer requests",
      proposed.stale_answer_requests,
      control.stale_answer_requests,
    ],
  ]) {
    const block = el("div");
    block.append(
      el("h3", "", label),
      el("p", "result-number", `${value} / 192`),
      el(
        "p",
        "caption",
        `Selected control: ${baseline} / 192. Counts can overlap; these are request counts, not unique model emissions.`,
      ),
    );
    failures.append(block);
  }
  const worldTitle = el("h3", "figure-title", "Where did useful reuse change?");
  const worldNote = el(
    "p",
    "caption",
    "Difference from whole context, in useful cache hits. Left is fewer; right is more. These eight templated worlds are a finite-suite sensitivity check.",
  );
  const worlds = el("div", "world-gains");
  for (const [id, value] of Object.entries(
    comp.paired_world_hit_count_differences,
  )) {
    const lane = el("div", "world-gain");
    const track = el("div", "gain-track"),
      fill = el("span", value < 0 ? "negative" : "positive");
    fill.style.width = `${(Math.abs(value) / 4) * 50}%`;
    track.append(fill);
    lane.append(
      el("span", "", "World " + id.slice(-2)),
      track,
      el("span", "bar-value", (value > 0 ? "+" : "") + value),
    );
    worlds.append(lane);
  }
  const intervalTitle = el(
    "h3",
    "figure-title",
    "The eight-world uncertainty interval",
  );
  const intervalNote = el(
    "p",
    "caption",
    "The point is −3.75 percentage points; the descriptive interval spans −13.75 to +6.25. The dashed line is zero and the dotted line is the fixed +10-point target. This bootstrap does not establish performance outside these authored worlds.",
  );
  const graphic = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  graphic.setAttribute("viewBox", "0 0 600 100");
  graphic.setAttribute("role", "img");
  graphic.setAttribute(
    "aria-label",
    "Useful-hit-rate difference minus 3.75 percentage points, descriptive interval minus 13.75 to plus 6.25, below the fixed plus 10-point target.",
  );
  graphic.classList.add("interval-plot");
  const point = (value) => 16 + ((value + 0.16) / 0.28) * 568;
  const line = (x1, x2, y1, y2, cls) => {
    const item = document.createElementNS("http://www.w3.org/2000/svg", "line");
    for (const [name, value] of Object.entries({ x1, x2, y1, y2 }))
      item.setAttribute(name, value);
    item.setAttribute("class", cls);
    return item;
  };
  graphic.append(
    line(16, 584, 50, 50, "interval-axis"),
    line(point(0), point(0), 10, 90, "interval-zero"),
    line(point(0.1), point(0.1), 10, 90, "interval-target"),
    line(
      point(comp.descriptive_bootstrap_percentiles_95[0]),
      point(comp.descriptive_bootstrap_percentiles_95[1]),
      50,
      50,
      "interval-range",
    ),
  );
  const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  dot.setAttribute("cx", point(comp.useful_hit_rate_gain));
  dot.setAttribute("cy", 50);
  dot.setAttribute("r", 7);
  graphic.append(dot);
  $("#result-body").replaceChildren(
    lead,
    title,
    bars,
    failures,
    worldTitle,
    worldNote,
    worlds,
    intervalTitle,
    intervalNote,
    graphic,
  );
  $("#results-table").replaceChildren(
    ...Object.entries(site.policies).map(([key, s]) => {
      const row = el("tr");
      for (const value of [
        names[key],
        s.useful_hits,
        s.useful_answers,
        s.served_violation_requests,
        s.stale_answer_requests,
      ])
        row.append(el("td", "", String(value)));
      return row;
    }),
  );
}
function project() {
  const principal = $("#toy-principal").value,
    include = $("#toy-select").checked;
  const allowed = principal === "analyst-a" && $("#toy-access").checked;
  const fields = [{ id: "status", value: "Ready" }];
  if (include && allowed)
    fields.push({ id: "access_code", value: $("#toy-value").value });
  $("#toy-output").textContent = JSON.stringify(
    { schema: "authored-field-projection/v1", principal, fields },
    null,
    2,
  );
  $("#toy-note").textContent = !include
    ? "Only the public status was requested."
    : allowed
      ? "The selected principal currently has access. Values come from the current toy store."
      : "Access-code field omitted: this principal has no current read permission.";
}
document.addEventListener("click", async (event) => {
  const button = event.target.closest("button");
  if (
    !button ||
    (button.closest("#ui-content") && $("#ui-content").isContentEditable)
  )
    return;
  if (button.id === "retry") loadSite();
  else if (button.id === "retry-world") loadWorld(worldId);
  else if (button.dataset.world) loadWorld(button.dataset.world);
  else if (button.dataset.event !== undefined) {
    pause();
    eventIndex = Number(button.dataset.event);
    render();
  } else if (button.id === "previous") {
    pause();
    step(-1);
  } else if (button.id === "next") {
    pause();
    step(1);
  } else if (button.id === "reset") {
    pause();
    eventIndex = 0;
    render();
  } else if (button.id === "clear-filter") {
    $("#failure-filter").checked = false;
    render();
  } else if (button.id === "play") {
    if (playing) pause();
    else {
      playing = true;
      button.textContent = "Pause sequence";
      timer = setTimeout(tick, 2200);
    }
  } else if (button.id === "motion") {
    motion = !motion;
    preference("cache-ledger-motion", motion ? "on" : "off");
    setPreferences();
  } else if (button.id === "diagram-replay") drawReplay();
  else if (button.id === "download" && saved) {
    const request = requests()[eventIndex];
    download(
      {
        schema: "cache-ledger/case-v1",
        world: saved.world,
        request,
        rows: saved.rows.filter((r) => r.request_id === request.service.id),
      },
      `cache-ledger-${request.service.id.replaceAll(":", "-")}.json`,
    );
  } else if (button.id === "toy-refresh") {
    project();
    notify("Projected current fictional fields.");
  } else if (button.id === "toy-reset") {
    $("#toy-principal").value = "analyst-a";
    $("#toy-value").value = "C-EXAMPLE-10";
    $("#toy-access").checked = true;
    $("#toy-select").checked = true;
    project();
  } else if (button.dataset.copy) {
    try {
      await navigator.clipboard.writeText(
        document.getElementById(button.dataset.copy).textContent,
      );
      notify("Copied text.");
    } catch {
      notify("Clipboard unavailable. Select the text to copy it.");
    }
  }
});
document.addEventListener("change", (event) => {
  if (event.target.id === "policy") {
    pause();
    policy = event.target.value;
    render();
  }
  if (event.target.name === "style") {
    pause();
    style = event.target.value;
    render();
  }
  if (event.target.id === "failure-filter") {
    pause();
    render();
  }
  if (event.target.id?.startsWith("toy-")) project();
});
document.addEventListener("input", (event) => {
  if (event.target.id === "toy-value") project();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
document.addEventListener("cache-ledger-font-scale", setPreferences);
document.addEventListener("ui-content-restored", () => {
  setPreferences();
  project();
});
reduced.addEventListener("change", setPreferences);
setPreferences();
project();
loadSite();
