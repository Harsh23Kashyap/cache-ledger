import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {inspect,packet} from './review-model.mjs';
const index=JSON.parse(readFileSync(new URL('../site-v2/review-index.json',import.meta.url)));let cases=0;
for(const world of index.site.worlds){const data=JSON.parse(readFileSync(new URL(`../site-v2/original/worlds/${world}.json`,import.meta.url)));
 for(const request of data.world.requests){const value=inspect(data,request.service.id);assert.equal(value.rows.length,7);assert.equal(value.fields.length,8);assert.deepEqual(value.rows.find(r=>r.arm==='declared').result,data.rows.find(r=>r.arm==='declared'&&r.request_id===request.service.id).result);
 for(const f of value.fields)assert.equal(f.readable,data.world.snapshots[request.snapshot].fields.find(x=>x.id===f.id).readers.includes(request.service.principal));
 for(const disposition of ['invalidate','reuse','audit'])assert.deepEqual(packet(data,{id:request.service.id,flagged:['d0.access_code'],disposition,notes:'review'},'sha').review,value);cases++;
 }
}
const data=JSON.parse(readFileSync(new URL('../site-v2/original/worlds/world-04.json',import.meta.url)));const v=inspect(data,'world-04:08:normal');assert.deepEqual(v.denied_ids,['d0.access_code']);assert.equal(v.fields.find(f=>f.id==='d0.access_code').declared_dependency,false);assert.equal(v.fields.find(f=>f.id==='d0.access_code').readable,false);assert.equal(v.rows.find(r=>r.arm==='whole-context').evaluation.denied_values.length,0);
assert.throws(()=>inspect(data,'missing'));assert.throws(()=>packet(data,{id:'world-04:08:normal',flagged:['missing'],disposition:'audit',notes:''},'sha'));assert.throws(()=>packet(data,{id:'world-04:08:normal',flagged:[],disposition:null,notes:''},'sha'));
console.log(JSON.stringify({pass:true,recordedRequests:cases,dispositionExports:cases*3,invalidCases:3,revocationOmissionAndStrongControl:true}));
