// Trusted launcher installs this convenience extension; the host enforces all permissions.
import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
const routes=['workspace_status','candidate_submit','develop_build','develop_quality','develop_screen','develop_measure','develop_stress','confirm_performance','confirm_cold_build','develop_profile','diagnostic_submit',
  'harness_submit','harness_activate','harness_status','harness_asset_save','harness_asset_restore','harness_asset_read',
  'history_list','history_search','history_read','engine_diff','history_artifact_read',
  'research_search','research_fetch','research_paper','research_repo','research_read','research_reuse',
  'dependency_fetch','asset_fetch','python_syntax_check','artifact_query','facts','save_checkpoint','continue_session','finish_exploration','submit_job','job_status','job_wait','job_cancel'];
const PAGE=192*1024, CAP=64*1024*1024;
const diagnosticBytes=process.env.EE_L3_OBJECTIVE==='1'?2*1024*1024:24*1024;
function send(op,args){
  const raw=JSON.stringify(args);
  return new Promise((yes,no)=>{
    const req=http.request({socketPath:'/gate/gateway.sock',method:'POST',path:'/rpc/'+op,
      headers:{'Content-Length':Buffer.byteLength(raw),'Content-Type':'application/json'}},res=>{
      const chunks=[];let count=0;
      res.on('data',x=>{count+=x.length;if(count>4*1024*1024){res.destroy();no(Error('reply limit'));return;}chunks.push(x);});
      res.on('error',no);res.on('end',()=>{try{yes({status:res.statusCode,result:JSON.parse(Buffer.concat(chunks))});}catch(e){no(e);}});
    });req.on('error',no);req.end(raw);
  });
}
async function sources(root, paths, maxFiles, maxBytes){
  if(!Array.isArray(paths)||paths.length>maxFiles||new Set(paths).size!==paths.length)throw Error('invalid paths: expected an array of unique relative file paths');
  const out=Object.create(null); let size=0;
  for(const file of paths){
    if(typeof file!=='string'||file.length>320||file.includes('\\')||file.split('/').some(p=>!p||p==='.'||p==='..'))throw Error(`invalid source path '${file}': use relative POSIX paths under ${root} without leading '/' or '..'`);
    const location=path.join(root,file);
    if(await fs.realpath(location)!==location)throw Error('symlink or noncanonical path');
    const stat=await fs.stat(location);
    if(!stat.isFile()||stat.size>(32*1024*1024)||size+stat.size>maxBytes)throw Error('file size limit');
    const data=await fs.readFile(location); size+=data.length;
    if(size>maxBytes)throw Error('file size limit');
    out[file]=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(data);
  }
  return out;
}
async function walkTree(root){
  const out=new Map();
  async function visit(dir,prefix){
    let entries;
    try{entries=await fs.readdir(dir,{withFileTypes:true});}catch(e){if(e.code==='ENOENT')return;throw e;}
    for(const ent of entries){
      if(ent.name==='__pycache__')continue;
      const rel=prefix?`${prefix}/${ent.name}`:ent.name;
      const full=`${dir}/${ent.name}`;
      if(ent.isDirectory()){await visit(full,rel);}
      else if(ent.isFile()){
        if(ent.name.endsWith('.pyc')||ent.name.endsWith('.pyo'))continue;
        const st=await fs.stat(full);
        out.set(rel,{full,size:st.size});
      }
    }
  }
  await visit(root,'');
  return out;
}
export async function collectWorkChanges(baseRoot='/input/engine',workRoot='/scratch/work'){
  try{
    const st=await fs.stat(baseRoot);
    if(!st.isDirectory())return undefined;
  }catch(_e){return undefined;}
  const [baseMap,workMap]=await Promise.all([walkTree(baseRoot),walkTree(workRoot)]);
  const deleted=[];
  for(const rel of baseMap.keys()){if(!workMap.has(rel))deleted.push(rel);}
  deleted.sort();
  const changed=Object.create(null);
  const workList=Array.from(workMap.entries());
  const BATCH=32;
  for(let i=0;i<workList.length;i+=BATCH){
    await Promise.all(workList.slice(i,i+BATCH).map(async([rel,wMeta])=>{
      const bMeta=baseMap.get(rel);
      if(!bMeta||wMeta.size!==bMeta.size){
        const wBuf=await fs.readFile(wMeta.full);
        changed[rel]=crypto.createHash('sha256').update(wBuf).digest('hex');
        return;
      }
      const [wBuf,bBuf]=await Promise.all([fs.readFile(wMeta.full),fs.readFile(bMeta.full)]);
      if(Buffer.compare(wBuf,bBuf)!==0){
        changed[rel]=crypto.createHash('sha256').update(wBuf).digest('hex');
      }
    }));
  }
  return {changed,deleted};
}
async function submit(op,body){
  const wire=Buffer.from(JSON.stringify(body));
  if(wire.length>CAP)throw Error('upload body limit');
  const started=await send('upload_begin',{size:wire.length,operation:op,sha256:crypto.createHash('sha256').update(wire).digest('hex')});
  if(started.status!==200)return started;
  const id=started.result.upload;
  for(let offset=started.result.next_offset??0;offset<wire.length;offset+=PAGE){
    const r=await send('upload_chunk',{upload:id,offset,data:wire.subarray(offset,offset+PAGE).toString('base64')});
    if(r.status!==200){await send('upload_cancel',{upload:id});return r;}
  }
  return await send('upload_finish',{upload:id});
}
async function assetPath(file){
  if(typeof file!=='string'||file.includes('\\')||file.split('/').some(p=>!p||p==='.'||p==='..'))throw Error('invalid asset path');
  const full=path.join('/scratch/harness',file);
  if(await fs.realpath(path.dirname(full))!==path.dirname(full))throw Error('redirected asset directory');
  return full;
}
async function saveAsset(file){
  const full=await assetPath(file);
  if(await fs.realpath(full)!==full)throw Error('redirected asset file');
  const handle=await fs.open(full,'r');
  try{
    const stat=await handle.stat();
    if(!stat.isFile()||!stat.size)throw Error('expected a nonempty file');
    const hash=crypto.createHash('sha256');
    const buf=Buffer.alloc(PAGE);
    for(let pos=0;pos<stat.size;){
      const {bytesRead}=await handle.read(buf,0,Math.min(PAGE,stat.size-pos),pos);
      if(!bytesRead)throw Error('asset changed');
      hash.update(buf.subarray(0,bytesRead));
      pos+=bytesRead;
    }
    const identity=hash.digest('hex'), size=stat.size;
    let reply=await send('harness_asset_put',{identity,size});
    while(reply.status===200&&!reply.result.committed){
      const offset=reply.result.next_offset;
      const {bytesRead}=await handle.read(buf,0,Math.min(PAGE,size-offset),offset);
      if(!bytesRead)throw Error('asset changed');
      reply=await send('harness_asset_put',{identity,size,offset,data:buf.subarray(0,bytesRead).toString('base64')});
    }
    return reply;
  }finally{await handle.close();}
}
async function restoreAsset(file,identity){
  const full=await assetPath(file);
  const handle=await fs.open(full,'wx');
  let committed=false;
  try{
    const hash=crypto.createHash('sha256');
    for(let offset=0;offset!==null;){
      const reply=await send('harness_asset_read',{identity,offset});
      if(reply.status!==200)return reply;
      const page=reply.result, block=Buffer.from(page.data_b64,'base64');
      if(page.identity!==identity||page.offset!==offset||
         crypto.createHash('sha256').update(block).digest('hex')!==page.chunk_sha256)throw Error('asset page differs');
      await handle.writeFile(block);
      hash.update(block);
      offset=page.next_offset;
    }
    if(hash.digest('hex')!==identity)throw Error('asset file checksum differs');
    committed=true;
    return {status:200,result:{identity,path:file}};
  }finally{
    await handle.close();
    if(!committed)await fs.unlink(full);
  }
}
async function unpackRepoAsset(slug,identity){
  if(typeof slug!=='string'||!/^[A-Za-z0-9._-]+$/.test(slug))throw Error('invalid repo slug');
  const chunks=[], hash=crypto.createHash('sha256');
  for(let offset=0;offset!==null;){
    const reply=await send('harness_asset_read',{identity,offset});
    if(reply.status!==200)return null;
    const page=reply.result, block=Buffer.from(page.data_b64,'base64');
    if(page.identity!==identity||page.offset!==offset||
       crypto.createHash('sha256').update(block).digest('hex')!==page.chunk_sha256)throw Error('repo asset page differs');
    chunks.push(block); hash.update(block); offset=page.next_offset;
  }
  if(hash.digest('hex')!==identity)throw Error('repo asset checksum differs');
  const tar=zlib.gunzipSync(Buffer.concat(chunks));
  const destRoot=path.posix.join('/scratch/refs/repos',slug);
  await fs.rm(destRoot,{recursive:true,force:true});
  await fs.mkdir(destRoot,{recursive:true});
  let pos=0, paxPath=null;
  while(pos+512<=tar.length){
    const hdr=tar.subarray(pos,pos+512); pos+=512;
    if(hdr.every(b=>b===0))break;
    const typeFlag=String.fromCharCode(hdr[156]||48);
    const sizeOct=hdr.subarray(124,136).toString('ascii').replace(/\0.*$/,'').trim();
    const size=sizeOct?parseInt(sizeOct,8):0;
    const data=tar.subarray(pos,pos+size);
    pos+=Math.ceil(size/512)*512;
    if(typeFlag==='x'){
      const text=data.toString('utf8');
      for(const line of text.split('\n')){
        const sp=line.indexOf(' ');
        if(sp>0){const kv=line.slice(sp+1); if(kv.startsWith('path='))paxPath=kv.slice(5);}}
      continue;
    }
    if(typeFlag==='L'){paxPath=data.toString('utf8').replace(/\0+$/,''); continue;}
    const nameRaw=hdr.subarray(0,100).toString('utf8').replace(/\0.*$/,'');
    const prefixRaw=hdr.subarray(345,500).toString('utf8').replace(/\0.*$/,'');
    const rel=(paxPath||(prefixRaw?`${prefixRaw}/${nameRaw}`:nameRaw)).replace(/^\/+/,'');
    paxPath=null;
    if(!rel||typeFlag==='g')continue;
    const parts=rel.split('/').filter(Boolean);
    if(!parts.length||rel.includes('\\')||parts.some(p=>p==='.'||p==='..'))throw Error('unsafe tar path');
    const target=path.posix.join(destRoot,...parts);
    if(typeFlag==='5'||rel.endsWith('/')){await fs.mkdir(target,{recursive:true});}
    else if(typeFlag==='0'||typeFlag==='\0'){
      await fs.mkdir(path.posix.dirname(target),{recursive:true});
      await fs.writeFile(target,data);
    }
  }
  return destRoot;
}
export default function(pi){
  pi.registerTool({name:'ee_rpc',label:'Level 3 experiment operations',
    description:'workspace_status: {parent?:engine digest} (read-only; usable even while a background job runs; reports dirty files in /scratch/work vs selected parent and vs workspace_base, already-in-parent edits, and parent-vs-workspace differences). candidate_submit: {paths?:[changed files relative to /scratch/work], deleted?:[paths], parent?:engine digest, build_args?:{build_type?,jobs?}, assets?:{alias:hf_bundle_sha256}, python_deps?:[wheel_sha256], dry_run?:boolean}. Omit parent to use workspace_base (does NOT auto-include sibling candidates); candidate_submit diffs strictly against parent, canonicalizes ee_runtime.json defaults/base-launch args and Python AST comments/docstrings (rejecting semantic duplicates with 409 semantic_duplicate_candidate), and returns changed_files_vs_parent, omitted_dirty_files (non-blocking for intentional splits), and warnings; set dry_run:true to preview without registering. python_syntax_check: {paths:[relative work paths]} or {engine} or {files:{path:src}} (zero-GPU Python syntax check; usable while GPU jobs run). Development: {engine:candidate digest} (develop_build -> develop_quality -> optional develop_screen ~5m non-scoring fast screen -> develop_measure provisional B+ vs frozen E0 + vs_parent -> confirm_performance under active confirmation_policy: source/native/Python changes trigger independent_cold build + develop_quality, while pure runtime-config overlays over a live/restored certified independent_cold ancestor reuse the certified binary without cold rebuild, followed by paired confirmation vs frozen E0 + replay verification). develop_profile: {engine, scenes?:[names], windows?:int, warm_waves?:0..4, synthetic?:{shared_prefix?:bool,prefix_tokens?:int,seed?:int}, inputs?:object} (non-scoring Nsight capture + wave_summary). diagnostic_submit: {engine, path:one UTF-8 Python script under /scratch/harness/diagnostics}; runs non-scoring within registered lease with no network and read-only Engine/asset mounts. harness_submit: {paths?:[relative UTF-8 files under /scratch/harness inside prompts/, skills/, extensions/, workflows/, memory/, or deps/ (<=128 files, <=160KiB/file, <=1MiB total; diagnostics/ is not a Harness dir)], load?:{prompts:[.md|.txt], skills:[.md with YAML frontmatter name & description], extensions:[.mjs|.js|.ts], workflows:[files], memory:[.md|.txt]}, merge_with_active?:boolean, deleted?:[paths], replace_all?:boolean, dry_run?:boolean} (recommended: pass merge_with_active:true to update/add files and optionally remove deleted:[...] while preserving all untouched active files and load entries; omitting active files without merge_with_active:true, deleted, or replace_all:true is rejected with 409 harness_omitted_active_files; in full-snapshot mode all 5 load keys are required; omit deps/ from load; returns version SHA-256 without activating). harness_activate: {version:sha256, expected:current active sha256} (required after harness_submit; takes effect on the next segment after save_checkpoint + continue_session). harness_status: {} (returns active Harness SHA-256 and submitted versions). Historical Archive (read-only, immutable, cross-segment & cross-run, paginated on demand, usable even while a background job runs; preserves recorded_protocol_version separately from offline rescores under active scoring policies): history_list: {kind?:runs|jobs|engines|segments|artifacts|notes|events, run_id?, segment?, engine?, operation?, status?, offset?, limit?}; history_search: {query, scope?:all|trace|notes|jobs|engines|artifacts, run_id?, segment?, engine?, offset?, limit?}; history_read: {kind:job|trace_entry|trace_segment|note|event, id, run_id?, offset?, limit?}; engine_diff: {engine:digest_or_8plus_prefix, base?:digest_or_e0, path?, offset?, limit?} (returns unified diff + ee_runtime.json + build_args); history_artifact_read: {identity, kind?, run_id?, offset?, limit?} (diagnostic stdout/scripts, profile wave_summary, archived Nsight kernel tables, build errors, saved Harness files). facts returns current refs, registered_candidates, harness_versions, history_archive summary, environment_facts, policy, and research guide (usable while GPU jobs run). artifact_query: {view:list|read|kernels, identity?, offset?, limit?} (live current-Worker diagnostic output, Nsight traces, and failed build error_artifact logs). submit_job: {operation,arguments}; job_status: {job}; job_wait: {job, timeout_seconds?} (event-driven blocking wait until the background job reaches terminal settled/failed state or timeout expires, while non-worker RPCs remain responsive; prefer over bash sleep polling); job_cancel: {job}. harness_asset_read: {identity, offset?, limit?}. Research & Assets (operate independently of GPU jobs and remain usable while background GPU jobs run): research_search: {query, count?, provider?:auto|exa|github|arxiv|deepseek, category?, include_text?, github_type?:code|issues|prs|repositories|commits, cached?, offset?}; research_fetch: {url} (returns page 1 directly; paginate via research_read); research_paper: {arxiv_id, format?:auto|tex|html} (fetches arXiv TeX/HTML full text, returns page 1 directly); research_repo: {repo:"owner/name", commit?:"<40-hex or branch/tag>", ref?, subpath?} (stages into /scratch/refs/repos/<slug>); research_read: {identity, offset}; research_reuse: {kind, paths, url?, revision?, license?, identity?}; asset_fetch: {kind:"pypi", name, version} | {kind:"huggingface", repo, revision?, paths?}. save_checkpoint: {engine, wip?:candidate digest}. continue_session: {checkpoint:id}. finish_exploration: {engine:qualified digest}.',
    parameters:{type:'object',properties:{operation:{type:'string',enum:routes},arguments:{type:'object'}},required:['operation','arguments']},
    async execute(_id,{operation,arguments:args}){
      let r;
      if(operation==='workspace_status'){
        const work_changes=await collectWorkChanges();
        const payload={...(args||{}),...(work_changes?{work_changes}:{})};
        r=Buffer.byteLength(JSON.stringify(payload))>32*1024?await submit(operation,payload):await send(operation,payload);
      }else if(operation==='candidate_submit'){
        const {paths=[], ...meta}=args||{};
        const work_changes=await collectWorkChanges();
        r=await submit(operation,{...meta,...(work_changes?{work_changes}:{}),files:await sources('/scratch/work',paths,2000,CAP/2)});
      }else if(operation==='harness_submit'){
        const {paths=[], ...meta}=args||{};
        r=await submit(operation,{...meta,files:await sources('/scratch/harness',paths,128,1024*1024)});
      }else if(operation==='diagnostic_submit'){
        if(typeof args.path!=='string'||!args.path.startsWith('diagnostics/')||args.path.includes('/../'))throw Error('diagnostic path must be under diagnostics/');
        const files=await sources('/scratch/harness',[args.path],1,diagnosticBytes);
        r=await submit(operation,{engine:args.engine,source:files[args.path]});
      }else if(operation==='python_syntax_check'&&Array.isArray(args.paths)){
        r=await send(operation,{files:await sources('/scratch/work',args.paths,64,4*1024*1024)});
      }else if((operation==='develop_profile'||operation==='submit_job')&&process.env.EE_L3_OBJECTIVE==='1'&&Buffer.byteLength(JSON.stringify(args))>32*1024){
        r=await submit(operation,args);
      }else if(operation==='research_repo'){
        r=await send(operation,args);
        if(r.status===200&&r.result&&r.result.identity&&r.result.slug){
          try{const staged=await unpackRepoAsset(r.result.slug,r.result.identity); if(staged)r.result.staged_path=staged;}catch(_e){}
        }
      }else if(operation==='harness_asset_save'&&process.env.EE_L3_OBJECTIVE==='1'){
        r=await saveAsset(args.path);
      }else if(operation==='harness_asset_restore'&&process.env.EE_L3_OBJECTIVE==='1'){
        r=await restoreAsset(args.path,args.identity);
      }else r=await send(operation,args);
      return {content:[{type:'text',text:JSON.stringify(r)}]};
    }});
}
