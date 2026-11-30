export const policies=[['whole-context','Whole context · selected control'],['declared','Model-declared dependencies'],['global-state','Whole permission state'],['minimal-context','Top-one context'],['authorized-fresh','Authorized fresh'],['query-only','Query only'],['unfiltered-fresh','Unfiltered fresh']];
export function inspect(data,id){
 const request=data.world.requests.find(r=>r.service.id===id);if(!request)throw Error('Select a recorded request.');
 const rows=policies.map(([arm,label])=>{const row=data.rows.find(r=>r.request_id===id&&r.arm===arm);if(!row)throw Error('All seven recorded policies are required.');return {label,...row};});
 const declared=rows.find(r=>r.arm==='declared'),snapshot=data.world.snapshots[request.snapshot],previous=data.world.snapshots[Math.max(0,request.snapshot-1)];
 const fields=snapshot.fields.map(f=>{const before=previous.fields.find(p=>p.id===f.id);return {...f,previous_version:before?.version,previous_readers:before?.readers||[],readable:f.readers.includes(request.service.principal),in_original_context:declared.result.original_context.includes(f.id),declared_dependency:declared.result.dependencies.some(d=>d[0]===f.id)};});
 return {request,rows,fields,denied_ids:declared.evaluation.denied_values.map(v=>v.id),stale_ids:declared.evaluation.stale_authorized_values.map(v=>v.id)};
}
export function packet(data,state,sha){
 const value=inspect(data,state.id);if(!['invalidate','reuse','audit'].includes(state.disposition)||typeof state.notes!=='string'||state.notes.length>1000||!Array.isArray(state.flagged)||new Set(state.flagged).size!==state.flagged.length||state.flagged.some(id=>!value.fields.some(f=>f.id===id)))throw Error('Record a disposition and valid field flags; notes must be 1,000 characters or fewer.');
 return {application:'Cache Ledger context-change review',notice:'Post-hoc reader review of saved fictional events. Field flags are investigation notes, not a new dependency policy, inference, repair or security certificate.',world_data_sha256:sha,world:data.world.world,request_id:state.id,reviewer_disposition:state.disposition,reviewer_notes:state.notes,flagged_fields:[...state.flagged],review:value};
}
