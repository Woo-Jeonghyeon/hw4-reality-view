// Run from the project root. Compare the two camera clocks in the existing GPU viewer.
import {spawn} from 'node:child_process';
import {mkdir,mkdtemp,readFile,writeFile,realpath,rm} from 'node:fs/promises';
import {basename,dirname,join,resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {pathToFileURL} from 'node:url';
import {setTimeout as sleep} from 'node:timers/promises';

const root='tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view';
const out=resolve('.orbit-review/road_surface_20s/viewer_samples');
await mkdir(out,{recursive:true});
const profile=await mkdtemp(join(tmpdir(),'hw4-surface-test-'));
const browser=spawn(join(process.env.ProgramFiles,'Google/Chrome/Application/chrome.exe'),[
  '--headless=new','--no-first-run','--disable-extensions','--remote-debugging-port=0',
  '--enable-unsafe-swiftshader','--user-data-dir='+profile,'about:blank'
],{windowsHide:true,stdio:'ignore'});
const until=async(fn,limit=90000)=>{
  const start=performance.now();
  while(performance.now()-start<limit){
    if(browser.exitCode!==null)throw Error('Headless Chrome exited '+browser.exitCode);
    const value=await fn();if(value)return value;
    await sleep(80);
  }
  throw Error('Viewer readiness timeout');
};
let ws;
try{
  const port=await until(async()=>(await readFile(join(profile,'DevToolsActivePort'),'utf8').catch(()=>'' )).split('\n')[0]);
  const tabs=await(await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);
  await new Promise((ok,fail)=>{ws.onopen=ok;ws.onerror=fail});
  let seq=0;const pending=new Map();
  ws.onmessage=({data})=>{
    const m=JSON.parse(data);
    if(pending.has(m.id)){
      const [ok,fail]=pending.get(m.id);pending.delete(m.id);
      if(m.error)fail(Error(m.error.message));else ok(m.result);
    }
  };
  const call=(method,params={})=>new Promise((ok,fail)=>{
    pending.set(++seq,[ok,fail]);ws.send(JSON.stringify({id:seq,method,params}));
  });
  const run=async expression=>{
    const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
    if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
    return r.result.value;
  };
  const url=pathToFileURL(resolve(root,'joint_fit.html'));
  if(process.argv.includes('--early-compare')){
    await call('Page.enable',{});
    await call('Page.addScriptToEvaluateOnNewDocument',{source:`
      document.addEventListener('DOMContentLoaded',()=>{
        window.earlyPhase=sceneReady;
        document.getElementById('laneCompare').click();
      },{once:true});
    `});
  }
  if(process.argv.includes('flatRoad')){
    await call('Page.enable',{});
    // Controlled ablation. Same sources, mask, pose, rasterizer and photo choice.
    await call('Page.addScriptToEvaluateOnNewDocument',{source:`{
      const p=WebGL2RenderingContext.prototype, original=p.shaderSource;
      window.flatAblation=0;
      p.shaderSource=function(shader,code){
        if(code.includes('float elevation(vec2 world){') && code.includes('uniform highp isampler2D heightMap;')){
          code=code.replace('float elevation(vec2 world){','float elevation(vec2 world){ return 0.;');
          window.flatAblation++;
        }
        return original.call(this,shader,code);
      };
    }`});
  }
  url.search=process.argv.includes('--verify-surface')?'?layer=surfaceRoad':
    (process.argv.includes('--joint-pass')||process.argv.includes('--height-pass')||process.argv.includes('--lane-pass')||process.argv.includes('--verge-pass')||process.argv.includes('--check-lanes')||process.argv.includes('--early-compare'))?'':'?camera=chase&layer=smooth&vehicles=recorded';
  if(process.argv.includes('--direct-manual'))url.hash='manual-road';
  await call('Page.navigate',{url:url.href});
  await until(()=>run(`(()=>{
    const error=document.querySelector('#state')?.textContent;
    if(error?.includes('Chrome'))throw Error(error);
    return typeof firstViewReady!=='undefined' && firstViewReady && !drawing;
  })()`));
  if(process.argv.includes('--check-manual')){
    const {checkManual}=await import('./check_manual_viewer.mjs');
    await checkManual(run,call,until,resolve('.orbit-review/road_surface_20s/hand_alignment'));
  }else if(process.argv.includes('--early-compare')){
    const state=await run(`[window.earlyPhase,el('mode').value,el('laneReference').value,view.width,ego.width,playbackIndex(frame),gl.getError()]`);
    if(JSON.stringify(state)!==JSON.stringify([false,'laneAB','laneFusion',1280,1280,79,0]))throw Error('Early comparison click lost: '+JSON.stringify(state));
    console.log('Before scene initialization, requested comparison survived:',state);
  }else if(process.argv.includes('--joint-pass')){
    const {captureJoint}=await import('./capture_joint.mjs');
    await captureJoint(run,resolve('.orbit-review/road_surface_20s/joint_geometry'));
  }else if(process.argv.includes('--height-pass')){
    const {captureHeight}=await import('./capture_height.mjs');
    await captureHeight(run,resolve('.orbit-review/road_surface_20s/right_sidewalk'),
      process.argv.includes('--controls-only'));
  }else if(process.argv.includes('--check-lanes')){
    const {checkLanes}=await import('./verify_lane_view.mjs');
    await checkLanes(run,resolve('.orbit-review/road_surface_20s/lane_study'));
  }else if(process.argv.includes('--verge-pass')){
    const {captureVerge,traceVerge}=await import('./capture_lanes.mjs');
    const path=resolve('.orbit-review/road_surface_20s/right_sidewalk');
    if(process.argv.includes('--trace-layers'))await traceVerge(run,path);
    else await captureVerge(run,path,process.argv.includes('--controls-only'));
  }else if(process.argv.includes('--lane-pass')){
    const {captureLanes}=await import('./capture_lanes.mjs');
    await captureLanes(run,resolve('.orbit-review/road_surface_20s/lane_study'),process.argv.slice(process.argv.indexOf('--lane-pass')+1));
  }else if(process.argv.includes('--verify-surface')){
    const {verifySurface}=await import('./verify_surface.mjs');
    await verifySurface(run,resolve('.orbit-review/road_surface_20s/surface_check'));
  }else if(process.argv.includes('--verify-local-road')){
    const {verifyLocalRoad}=await import('./verify_local_road.mjs');
    await verifyLocalRoad(run,resolve('.orbit-review/road_surface_20s'));
  }else if(process.argv.includes('--verify-video')){
    const href=await run(`(()=>{
      const link=document.querySelector('a[href$="road_geometry_before_after_20s.mp4"]');
      if(!link)throw Error('Comparison link missing');
      link.closest('details').open=true;
      return link.href;
    })()`);
    await call('Page.navigate',{url:href});
    await until(()=>run('document.querySelector("video")?.readyState>=2'));
    const info=await run(`(async()=>{
      const v=document.querySelector('video');v.muted=true;
      v.currentTime=8.5;await v.play();await new Promise(ok=>setTimeout(ok,400));v.pause();
      const progressed=v.currentTime;
      const seeked=new Promise(ok=>v.addEventListener('seeked',ok,{once:true}));
      v.currentTime=599/30;await seeked;
      return [v.videoWidth,v.videoHeight,v.duration,progressed,v.currentTime];
    })()`);
    if(info[0]!==1280 || info[1]!==954 || Math.abs(info[2]-20)>.01 || info[3]<=8.5 || info[4]<19.96)throw Error('Movie playback failed '+info);
    console.log('Viewer comparison link, playback at 8.5 s and last-frame seek verified',info);
  }else{
  await run(`(()=>{stop();viewerHome();mode='smooth';el('mode').value=mode;
    for(const id of ['vehicles','currentRaw','frontBg','localRoad'])el(id).checked=false;
    if(!drivePlayback.sourcePoses||drivePlayback.sourcePoses.length!==600)throw Error('Exposure table missing');
    window.nativeRoadCheck=drivePlayback.sourcePoses;
  })()`);
  const ticks=[...new Set([...Array.from({length:36},(_,i)=>i*17),255,298,510,599])].sort((a,b)=>a-b);
  const poses=[];
  for(const camera of ['front','left_pillar','right_pillar']){
    for(const k of ticks){
      const shots=await run(`(async()=>{
        sourceCamera.value='${camera}';frame=playbackTime(${k});await update();while(drawing)await nextFrame();
        if(el('state').textContent || sourceCanvas.dataset.frame!=='${k}' || currentOn() || F!==sourceRig[sourceCamera.value].focal)throw Error('Wrong source view');
        const result={};
        for(const [name,poses] of [['display',drivePlayback.poses],['exposure',window.nativeRoadCheck]]){
          drivePlayback.sourcePoses=poses;
          const c=camera(frame);await sort(c);result[name+'_eye']=c.eye;
          for(const layer of ['gs','smooth']){
            render(c,layer,frame);
            if(gl.getError())throw Error('GL error');
            result[name+'_'+layer]=view.toDataURL('image/png').split(',')[1];
          }
        }
        drivePlayback.sourcePoses=window.nativeRoadCheck;return result;
      })()`);
      const item={camera,k};
      for(const [key,value] of Object.entries(shots)){
        if(key.endsWith('_eye'))item[key]=value;
        else await writeFile(join(out,[k,camera,key].join('_')+'.png'),Buffer.from(value,'base64'));
      }
      poses.push(item);
      if(k%85===0)console.log(camera,k,'of 600');
    }
  }
  await writeFile(join(out,'poses.json'),JSON.stringify(poses));
  console.log('Compared',poses.length,'source/camera pairs with both clocks and layers');
  }
}finally{
  ws?.close();
  if(browser.exitCode===null){
    const closed=new Promise(done=>browser.once('close',done));
    browser.kill();await closed;
  }
  const owned=await realpath(profile);
  if(dirname(owned)===await realpath(tmpdir()) && basename(owned).startsWith('hw4-surface-test-')){
    await rm(owned,{recursive:true,force:true,maxRetries:4,retryDelay:300});
  }
}
