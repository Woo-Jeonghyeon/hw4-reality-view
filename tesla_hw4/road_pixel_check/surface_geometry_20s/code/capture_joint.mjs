import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

export async function captureJoint(run,root){
  assert.ok(await run("Boolean(el('jointJump'))"),'Missing joint comparison');
  const dir=join(root,'frames');
  await mkdir(dir,{recursive:true});
  const test=await run(`(async()=>{
    el('jointJump').click();while(drawing)await nextFrame();
    const state=[el('mode').value,playbackIndex(frame),view.width,el('state').textContent];
    const cv=document.createElement('canvas');cv.width=W*2;cv.height=H;
    const ctx=cv.getContext('2d',{willReadFrequently:true});
    const diff=()=>{
      render(camera(),mode,frame);ctx.drawImage(view,0,0);
      const a=ctx.getImageData(0,0,W,H).data,b=ctx.getImageData(W,0,W,H).data;
      return a.reduce((n,v,i)=>n+(Math.abs(v-b[i])>3),0)
    };
    let photo=0,splat=0;const baseline=[];
    for(const k of [173,225,295,397,481]){
      frame=playbackTime(k);await update();while(drawing)await nextFrame();
      const d=diff();photo+=d;
      el('jointGs').click();while(drawing)await nextFrame();
      splat+=diff();
      el('jointGs').click();while(drawing)await nextFrame();
      if(diff()!==d||gl.getError())throw Error('Render mismatch '+k);
      el('jointOn').click();while(drawing)await nextFrame();
      const off=diff();baseline.push([k,d,off]);
      if(off>36)throw Error('Unmatched baseline '+JSON.stringify(baseline));
      el('jointOn').click();while(drawing)await nextFrame();
    }
    const extract=offset=>{
      render(camera(),mode,frame);ctx.drawImage(view,0,0);
      return ctx.getImageData(offset,0,W,H).data;
    };
    const combined=extract(W);
    el('laneCompare').click();while(drawing)await nextFrame();
    if(view.width!==W||el('jointOn').parentElement.hidden)throw Error('Single joint mode unavailable');
    const solo=extract(0);
    const mismatched=solo.reduce((n,v,i)=>n+(Math.abs(v-combined[i])>3),0);
    if(mismatched>36)throw Error('Single output differs '+mismatched);
    el('laneCompare').click();while(drawing)await nextFrame();
    if(view.width!==2*W||!el('photoLabel').textContent.includes('공동 보정'))throw Error('Return to pair failed');
    return {state,photo,splat,baseline,mismatched};
  })()`);
  console.log('Joint on/off',test);
  assert.deepEqual(test.state,['laneAB',173,1280,'']);
  assert.ok(test.photo>0&&test.splat>0);
  if(process.argv.includes('--verify-movie')){
    const status=await run(`(async()=>{
      const video=document.createElement('video');
      video.muted=true;video.preload='auto';
      const wait=event=>new Promise((resolve,reject)=>{
        video.addEventListener(event,resolve,{once:true});
        video.addEventListener('error',()=>reject(Error('Joint comparison video failed')),{once:true});
      });
      const ok=wait('loadeddata');
      video.src=document.querySelector('a[href$="road_joint_20s.mp4"]').href;await ok;
      const seek=wait('seeked');video.currentTime=5.77;await seek;
      await video.play();await new Promise(r=>setTimeout(r,420));video.pause();
      const end=wait('seeked');const play=video.currentTime;video.currentTime=599/30;await end;
      const pairs=[];
      for(const cam of ['front','right_pillar','left_pillar','chase']){
        sourceCamera.value=cam;sourceCamera.dispatchEvent(new Event('change'));
        while(drawing)await nextFrame();
        at(playbackTime(295));while(drawing)await nextFrame();
        if(el('state').textContent||gl.getError())throw Error('Pose failed '+cam);
        pairs.push([cam,view.width,el('sourceRaw').hidden,playbackIndex(frame)]);
      }
      return [video.duration,video.videoWidth,video.videoHeight,play,video.currentTime,pairs];
    })()`);
    console.log('Joint film and poses',status);
    assert.deepEqual(status.slice(0,3),[20,1280,900]);
    assert.ok(status[3]>5.77&&status[4]>19.96);
    for(const [cam,w,hidden,k] of status[5])assert.deepEqual([w,hidden,k],[1280,cam==='chase',295]);
  }
  if(process.argv.includes('--controls-only'))return;
  if(process.argv.includes('--source-pairs')){
    const base=join(root,'sources');
    await mkdir(base,{recursive:true});
    for(const cameraName of ['front','right_pillar']){
      const camDir=join(base,cameraName);await mkdir(camDir,{recursive:true});
      const ready=await run(`(async()=>{
        el('sourceCamera').value='${cameraName}';
        el('sourceCamera').dispatchEvent(new Event('change'));while(drawing)await nextFrame();
        return [el('sourceCamera').value,view.width,el('sourceRaw').hidden,el('state').textContent];
      })()`);
      assert.deepEqual(ready,[cameraName,1280,false,'']);
      for(let k=1;k<600;k+=3){
        const png=await run(`(async()=>{
          frame=playbackTime(${k});await update();while(drawing)await nextFrame();
          if(el('state').textContent||sourceCanvas.dataset.frame!==String(${k})||document.body.dataset.rendered!==String(frame))throw Error('Invalid pair '+frame);
          render(camera(),mode,frame);if(gl.getError())throw Error('WebGL draw failed');
          // The identical raw frame is decoded from source_views.mp4 by joint_source.py.
          const cv=document.createElement('canvas');cv.width=2*W;cv.height=H;
          const ctx=cv.getContext('2d');ctx.drawImage(view,0,0);
          return cv.toDataURL().split(',')[1]
        })()`);
        await writeFile(join(camDir,String(k).padStart(3,'0')+'.png'),Buffer.from(png,'base64'));
        if(k%150===1)console.log('Source pair',cameraName,k);
      }
    }
    if(!process.argv.includes('--with-chase'))return;
    await run(`(async()=>{
      el('sourceCamera').value='chase';
      el('sourceCamera').dispatchEvent(new Event('change'));while(drawing)await nextFrame();
      if(hasSourceCamera()||view.width!==1280)throw Error('Could not restore chase camera');
    })()`);
  }
  const picks=process.argv.includes('--sample')?[40,107,156,173,209,230,254,295,340,392,446,499,527,575]:Array.from({length:600},(_,i)=>i);
  for(const k of picks){
    const png=await run(`(async()=>{
      frame=playbackTime(${k});await update();while(drawing)await nextFrame();
      if(el('state').textContent||document.body.dataset.rendered!==String(frame))throw Error('Seek '+frame);
      render(camera(),mode,frame);if(gl.getError())throw Error('WebGL draw failed');
      const cv=document.createElement('canvas');cv.width=view.width;cv.height=H;
      const ctx=cv.getContext('2d');ctx.drawImage(view,0,0);ctx.drawImage(ego,0,0);
      return cv.toDataURL().split(',')[1]
    })()`);
    await writeFile(join(dir,String(k).padStart(3,'0')+'.png'),Buffer.from(png,'base64'));
    if(k%100===0)console.log('Joint frame',k);
  }
}
