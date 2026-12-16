import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';

export async function checkLanes(run,folder){
  await mkdir(folder,{recursive:true});
  const start=await run(`[el('mode').value,view.width,view.height,playFrames,registeredRoad,frontLock,!!drawNearLane,el('extraView').open]`);
  console.log('Initial state',start);
  assert.deepEqual(start,['rightRoad',640,360,600,true,true,true,false]);
  assert.deepEqual(await run(`[playbackIndex(frame),el('time').value,el('stamp').textContent,el('seam').textContent]`),[79,'79','2.63초','2.63초']);
  await run(`window.reviewControls=(()=>{
    const wait=async()=>{while(drawing)await nextFrame();if(el('state').textContent||gl.getError())throw Error('Viewer render error '+el('state').textContent)};
    const select=async name=>{el('mode').value=name;el('mode').dispatchEvent(new Event('change'));await wait()};
    const seek=async k=>{stop();el('time').value=k;el('time').dispatchEvent(new Event('input'));await wait();
      if(playbackIndex(frame)!==k||Number(document.body.dataset.rendered)!==frame)throw Error('Seek '+k)};
    function pixels(panel=0){
      render(camera(),mode,frame);
      const cv=document.createElement('canvas');cv.width=W;cv.height=H;const ctx=cv.getContext('2d');
      ctx.drawImage(view,-panel*W,0);ctx.drawImage(ego,-panel*W,0);
      return ctx.getImageData(0,0,W,H).data;
    }
    function diff(a,b){
      let max=0,n=0,sum=0;
      for(let i=0;i<a.length;i++){const d=Math.abs(a[i]-b[i]);max=Math.max(d,max);sum+=d;if(d>2)n++}
      return [max,n,sum/a.length];
    }
    return {seek,select,wait,pixels,diff};
  })();true`);
  const shortcut=await run(`(async()=>{
    const {wait,pixels,diff,select}=reviewControls;
    el('rightMarkJump').click();await wait();
    const state=[el('mode').value,el('laneReference').value,playbackIndex(frame),view.width,el('stamp').textContent];
    const before=pixels(0),after=pixels(1);
    el('laneCompare').click();await wait();const right=diff(after,pixels());
    await select('laneFusion');const left=diff(before,pixels());
    await select('rightRoad');return [state,left,right,diff(before,after)];
  })()`);
  assert.deepEqual(shortcut[0],['laneAB','laneFusion',173,1280,'5.77초']);
  assert.ok(shortcut[1][2]<.05&&shortcut[2][2]<.05&&shortcut[3][1]>1000);
  console.log('5.77 second shortcut',JSON.stringify(shortcut));
  const toggles=await run(`(async()=>{
    const {wait}=reviewControls;
    el('seven').click();await wait();el('laneCompare').click();await wait();
    const before=[el('mode').value,view.width,playbackIndex(frame),el('laneCompare').getAttribute('aria-pressed')];
    el('seam').click();await wait();el('laneCompare').click();await wait();
    return [...before,el('mode').value,view.width,playbackIndex(frame),el('laneCompare').getAttribute('aria-pressed')];
  })()`);
  assert.deepEqual(toggles,['laneAB',1280,210,'true','rightRoad',640,79,'false']);
  const refs=await run(`(async()=>{
    const {seek,select,wait,pixels,diff}=reviewControls;
    const choices=['laneFusion','surfaceRoad','laneRoad','smooth'];
    el('localRoad').checked=false;
    await seek(106);const right=pixels();const result=[];
    for (const ref of choices){
      await select(ref);const left=pixels();
      const btn=el('laneCompare');const y=btn.getBoundingClientRect().top;
      btn.click();await wait();
      result.push([el('laneReference').value,view.width,playbackIndex(frame),
        diff(left,pixels(0))[2],diff(right,pixels(1))[2],Math.abs(btn.getBoundingClientRect().top-y)]);
      btn.click();await wait();
    }
    await select('surfaceRoad');el('laneCompare').click();await wait();
    for (const ref of choices.slice().reverse()){
      const sel=el('laneReference');sel.value=ref;sel.dispatchEvent(new Event('change'));await wait();
      if(view.width!==1280||el('gsLabel').textContent!==sel.selectedOptions[0].textContent)throw Error('Bad comparison reference');
    }
    el('laneCompare').click();await wait();return result;
  })()`);
  console.log('3.53s, reference, width, frame, pixel mismatch, button drift',refs);
  for (const [i,ref] of ['laneFusion','surfaceRoad','laneRoad','smooth'].entries()){
    assert.deepEqual(refs[i].slice(0,3),[ref,1280,106]);
    assert.ok(refs[i].slice(3).every(d=>d<.05));
  }
  const rewind=await run(`(async()=>{
    const {seek,pixels,diff}=reviewControls;
    await seek(79);const first=pixels();await seek(599);await seek(79);
    return diff(first,pixels());
  })()`);
  assert.ok(rewind[2]<.05,'Later observations changed earlier playback: '+rewind);
  for(const k of [0,39,79,122,173,210,292,332,431,510,599]){
    const result=await run(`(async()=>{
      const {seek,select,wait,pixels,diff}=reviewControls;
      viewerHome();el('localRoad').checked=false;
      await select('rightRoad');await seek(${k});const improved=pixels();
      await select('laneFusion');const original=pixels();
      el('laneReference').value='laneFusion';
      await select('laneAB');
      const left=pixels(0),right=pixels(1);
      return [view.width,ego.width,diff(original,left),diff(improved,right),diff(left,right),el('state').textContent,gl.getError()];
    })()`);
    console.log('Synchronized panels',k,JSON.stringify(result));
    assert.deepEqual(result.slice(0,2),[1280,1280]);
    assert.ok(result[2][2]<.05 && result[3][2]<.05);
    if(k>30)assert.ok(result[4][1]>30);
    assert.equal(result[5],'');assert.equal(result[6],0);
  }
  const checks=await run(`(async()=>{
    const {select,seek,wait,pixels,diff}=reviewControls;
    await select('rightRoad');await seek(255);const a=pixels();
    orbitTo(az+Math.PI/2);await update();await wait();const b=pixels();
    orbitTo(az+Math.PI/2);await update();await wait();const c=pixels();
    viewerHome();await update();await wait();const home=pixels();
    const sync=[];
    for(const cam of sourceNames){
      sourceCamera.value=cam;sourceCamera.dispatchEvent(new Event('change'));await wait();
      const im=pixels();sync.push([cam,sourceCanvas.dataset.frame,el('mode').value,view.width,diff(im,a)[1]]);
    }
    viewerHome();await update();await wait();
    await select('surfaceRoad');await seek(79);const sur=pixels();
    await select('gs');const gsOnly=pixels();await select('rightRoad');const fresh=pixels();
    await seek(598);el('play').click();await new Promise(ok=>setTimeout(ok,1100));stop();await update();await wait();
    return [diff(a,b)[1],diff(b,c)[1],diff(a,home)[2],sync,diff(sur,fresh)[1],diff(gsOnly,fresh)[1],playbackIndex(frame),view.width,gl.getError()];
  })()`);
  console.log('Orbit, three source poses, mode switch, loop',JSON.stringify(checks));
  assert.ok(checks[0]>5000&&checks[1]>5000&&checks[2]<.05);
  for(const row of checks[3]){assert.deepEqual(row.slice(1,4),['255','rightRoad',640]);assert.ok(row[4]>5000)}
  assert.ok(checks[4]>1000&&checks[5]>1000&&checks[6]>0&&checks[6]<180);
  assert.deepEqual(checks.slice(7),[640,0]);
  const movie=await run(`(async()=>{
    const a=document.querySelector('#compareTools a[href$="right_lane_20s.mp4"]');
    if(!a)throw Error('Missing road video link');
    const v=document.createElement('video');v.muted=true;v.preload='auto';
    const ready=event=>new Promise((ok,fail)=>{
      v.addEventListener(event,ok,{once:true});v.addEventListener('error',()=>fail(Error('Video playback failed')),{once:true});
    });
    const loaded=ready('loadeddata');v.src=a.href;await loaded;
    v.currentTime=2.63;await v.play();await new Promise(r=>setTimeout(r,500));v.pause();
    const played=v.currentTime;const seeked=ready('seeked');v.currentTime=599/30;await seeked;
    return [v.videoWidth,v.videoHeight,v.duration,played,v.currentTime];
  })()`);
  assert.deepEqual(movie.slice(0,3),[1920,1080,20]);
  assert.ok(movie[3]>2.63 && movie[4]>19.96);
  console.log('Rewind error, movie playback and seek',rewind,movie);
  await writeFile(join(folder,'ui-check.json'),JSON.stringify({start,toggles,refs,rewind,checks,movie},null,2));
}
