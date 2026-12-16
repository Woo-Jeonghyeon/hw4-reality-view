// Run from the project root with Node 22+. Headless local QA; no existing browser profile.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdir,mkdtemp,readFile,writeFile,realpath,rm,rename} from 'node:fs/promises';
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
const until=async(fn,limit=180000)=>{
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

  const expected=JSON.parse((await readFile(resolve(root,'approved_road.js'),'utf8')).split('=',2)[1].trim().replace(/;$/,''));
  assert.match(expected.sha256,/^[0-9a-f]{64}$/i);
  const size={width:1440,height:900,deviceScaleFactor:1,mobile:false};
  await call('Emulation.setDeviceMetricsOverride',size);
  await call('Runtime.enable');
  await call('Page.navigate',{url:url.href});
  const rows=[];
  const ready=async()=>until(async()=>{
    const value=await run(`(()=>{
      const err=document.querySelector('#state')?.textContent;
      if(err?.includes('Chrome')||err?.includes('Error'))return {err};
      if(typeof firstViewReady==='undefined'||!firstViewReady||drawing||dirty)return null;
      return {k:playbackIndex(frame),rendered:document.body.dataset.rendered===String(frame),
        source:drivePlayback.sourceSeq[playbackIndex(frame)],mode:el('mode').value,full:el('vPhoto').checked,
        compare:el('fixedDiff').checked,disabled:el('fixedDiff').disabled,
        stamp:el('stamp').textContent,ref:el('laneReference').value,
        gsCount:window.hw4PatchedFloor?.reduce((s,n)=>s+n,0),road:view.dataset.road,roadFrame:view.dataset.roadFrame,
        atlasKey:view.dataset.roadKey,rawCrops:!!window.hw4ManualCrops,
        size:[view.width,view.height],error:gl.getError()};
    })()`);
    if(value?.err)throw Error(value.err);
    return value;
  });
  const click=async id=>{await run(`el('${id}').click()`);await ready()};
  const shoot=async (k,kind)=>{
    const row=await ready(), photo=kind!=='gs',pair=kind==='pair';
    console.log(kind,k,row.stamp,'source',row.source,'GS',row.gsCount,'mode',row.mode,'photo tick',row.roadFrame);
    assert.equal(row.error,0);
    assert.equal(row.mode,photo?'rightRoad':'gs');
    assert.equal(row.full,photo);
    assert.equal(row.compare,pair);
    assert.equal(row.disabled,!photo);
    assert.equal(row.ref,'jointBase');
    assert.deepEqual(row.size,[pair?1280:640,360]);
    assert.equal(row.k,k);assert.equal(row.rendered,true);
    assert.equal(row.gsCount,598836,'Unexpected number of corrected Gaussian vertices');
    if(rows.length)assert.equal(row.gsCount,rows[0].gsCount);
    if(photo){
      assert.equal(row.road,expected.sha256);
      assert.equal(row.roadFrame,String(k));
      assert.equal(row.rawCrops,false);
      assert.equal(row.atlasKey,String(Math.floor(k/15)));
    }
    await sleep(110);
    const name='final_'+String(k).padStart(3,'0')+'_'+kind+'.png';
    const shot=await call('Page.captureScreenshot',{format:'png',fromSurface:true});
    await writeFile(join(out,name),Buffer.from(shot.data,'base64'));
    rows.push({name,...row});
  };
  await ready();
  // 1.22s at the native camera rate is frame #416; the closest 30Hz timeline tick is 37.
  for(const k of [37,79,298,599]){
    await run(`el('time').value=${k};el('time').dispatchEvent(new Event('input',{bubbles:true}))`);
    await shoot(k,'photo');
    await click('fixedDiff');await shoot(k,'pair');
    await click('vPhoto');await shoot(k,'gs');
    await click('vPhoto');
  }
  const final=await ready();
  assert.equal(final.mode,'rightRoad');assert.equal(final.compare,false);
  assert.equal(final.road,expected.sha256);assert.equal(final.roadFrame,'599');
  await writeFile(join(out,'final_checks.json'),JSON.stringify(rows,null,2)+'\n');
  console.log('Verified',rows.length,'views',expected.sha256);
  if(process.argv.includes('--video')){
    await click('fixedDiff');
    const name=resolve(root,'fixed_calibration/joint_fit/smooth_drive_20s.mp4');
    const tmp=name.replace('.mp4','.pending.mp4');
    const enc=spawn(process.env.HW4_FFMPEG||'ffmpeg',
      ['-y','-v','error','-f','image2pipe','-framerate','30','-c:v','mjpeg','-i','pipe:0',
       '-an','-pix_fmt','yuv420p','-c:v','libx264','-crf','16','-preset','veryfast','-movflags','+faststart',tmp],
      {windowsHide:true,stdio:['pipe','ignore','inherit']});
    const done=new Promise((res,rej)=>{enc.once('close',res);enc.once('error',rej)});
    await run(`window.reviewCanvas=document.createElement('canvas');
      reviewCanvas.width=1280; reviewCanvas.height=402; true`);
    try{
      for(let k=0;k<600;k++){
        const shot=await run(`(async()=>{
          frame=playbackTime(${k});await update();
          if(document.body.dataset.rendered!==String(frame)||view.dataset.roadFrame!==String(${k})||view.width!==1280)throw Error('wrong frame '+${k});
          const a=reviewCanvas.getContext('2d');
          a.fillStyle='#0c1216';a.fillRect(0,0,1280,402);
          a.drawImage(view,0,42);a.drawImage(ego,0,42);
          a.fillStyle='#f2e5c6';a.font='bold 17px Malgun Gothic, sans-serif';
          a.fillText('기존 사진 노면',17,28);
          a.fillStyle='#78e6ce';a.fillText('새 캘리로 쌓은 사진 노면',656,28);
          a.fillStyle='#b5c1c8';a.font='15px monospace';
          a.fillText('HW4  #'+drivePlayback.sourceSeq[${k}]+'    '+(${k}/30).toFixed(2)+' s',1070,27);
          a.fillStyle='#0c1216';a.fillRect(639,42,2,360);
          if(gl.getError()!==0)throw Error('WebGL error');
          return reviewCanvas.toDataURL('image/jpeg',.97).split(',')[1];
        })()`);
        await new Promise((res,rej)=>enc.stdin.write(Buffer.from(shot,'base64'),e=>e?rej(e):res()));
        if((k+1)%60===0)console.log('Rendered',k+1);
      }
    }finally{enc.stdin.end()}
    assert.equal(await done,0);
    await rename(tmp,name);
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
