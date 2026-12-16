// Same pose for each pass. Capture the unscaled canvas, including the ego layer.
import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

// Drop one draw pass at a time in the headless test page. Keep the same
// projection, Gaussian sort order, occlusion mask, and photo timestamps.
export async function traceVerge(run,root){
  const result=await run(`(async()=>{
    el('vergeJump').click();while(drawing)await nextFrame();
    if(playbackIndex(frame)!==173||previewDraw)throw Error('Expected paused 5.77s view');
    const cv=document.createElement('canvas');cv.width=1280;cv.height=360;
    const ctx=cv.getContext('2d'),out={};
    const capture=name=>{
      render(camera(),mode,frame);
      ctx.drawImage(view,0,0);
      const err=gl.getError();if(err)throw Error('GL '+err);
      out[name]=cv.toDataURL().split(',')[1];
    };
    capture('all');
    const raw=gl.drawArrays;
    gl.drawArrays=function(...args){
      if(gl.getParameter(gl.CURRENT_PROGRAM)!==photo.program)raw.apply(gl,args);
    };
    capture('withoutAtlas');gl.drawArrays=raw;
    const points=gl.drawElements;
    gl.drawElements=function(...args){
      if(gl.getParameter(gl.CURRENT_PROGRAM)!==gs.program)points.apply(gl,args);
    };
    capture('withoutGS');gl.drawElements=points;
    const skip=()=>{};
    const layers={front:drawFrontRoad,mark:drawOwnedMark,boundary:drawLaneBoundary,
                  grass:drawNearGrass,surface:observedSurface.draw,near:drawNearLane,
                  right:drawRightLane,horizon:drawCurrentHorizon};
    for(const name of Object.keys(layers)){
      drawFrontRoad=name==='front'?skip:layers.front;
      drawOwnedMark=name==='mark'?skip:layers.mark;
      drawLaneBoundary=name==='boundary'?skip:layers.boundary;
      drawNearGrass=name==='grass'?skip:layers.grass;
      observedSurface.draw=name==='surface'?skip:layers.surface;
      drawNearLane=name==='near'?skip:layers.near;
      drawRightLane=name==='right'?skip:layers.right;
      drawCurrentHorizon=name==='horizon'?skip:layers.horizon;
      capture('without_'+name);
    }
    drawCurrentHorizon=layers.horizon;
    const mask=new Uint8Array(W*H*4);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER,maskBuffer);
    gl.readPixels(0,0,W,H,gl.RGBA,gl.UNSIGNED_BYTE,mask);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER,null);
    const maskRow=Array.from({length:55},(_,i)=>mask[4*((H-1-190)*W+510+i)+3]);
    el('showSky').checked=false;render(camera(),'gs',frame);ctx.drawImage(view,0,0);
    out.gs= cv.toDataURL().split(',')[1];
    return {maskRow,out};
  })()`);
  console.log('Foreground opacity x510-564',result.maskRow.join(','));
  const dir=join(root,'overlap_layers');
  await mkdir(dir,{recursive:true});
  for(const [name,data] of Object.entries(result.out)){
    await writeFile(join(dir,name+'.png'),Buffer.from(data,'base64'));
  }
}

export async function captureVerge(run,root,controlsOnly=false){
  const dir=join(root,'frames');
  await mkdir(dir,{recursive:true});
  const state=await run(`(async()=>{
    el('vergeJump').click();while(drawing)await nextFrame();
    return [el('mode').value,el('laneReference').value,el('vergeOn').checked,
            playbackIndex(frame),typeof drawVerge,view.width,el('state').textContent]
  })()`);
  assert.deepEqual(state,['laneAB','priorVerge',true,173,'function',1280,'']);
  const check=await run(`(async()=>{
    function panel(offset){
      render(camera(),mode,frame);
      const cv=document.createElement('canvas');cv.width=W;cv.height=H;
      const ctx=cv.getContext('2d');ctx.drawImage(view,-offset,0);ctx.drawImage(ego,-offset,0);
      return ctx.getImageData(0,0,W,H).data;
    }
    const before=panel(0),after=panel(W);
    el('vergeOn').click();while(drawing)await nextFrame();
    const splitOffLeft=panel(0),splitOffRight=panel(W);
    if(el('laneReference').value!=='priorVerge')throw Error('Left reference changed on toggle');
    el('vergeOn').click();while(drawing)await nextFrame();
    el('laneCompare').click();while(drawing)await nextFrame();const on=panel(0);
    el('vergeOn').click();while(drawing)await nextFrame();const off=panel(0);
    const mismatch=(a,b)=>a.reduce((s,v,i)=>s+(Math.abs(v-b[i])>2),0);
    return [mismatch(on,after),mismatch(off,splitOffRight),mismatch(after,before),mismatch(splitOffLeft,before),mismatch(splitOffRight,off)]
  })()`);
  assert.ok(check[0]<100&&check[1]<100&&check[2]>0&&check[3]===0&&check[4]===0,JSON.stringify(check));
  console.log('Matched single and split modes at 5.77 s',check);
  if(controlsOnly){
    const movie=await run(`(async()=>{
      const video=document.createElement('video');
      video.muted=true;video.preload='auto';
      const event=name=>new Promise((ok,fail)=>{
        video.addEventListener(name,ok,{once:true});
        video.addEventListener('error',()=>fail(Error('Sidewalk comparison MP4 decode failed')),{once:true});
      });
      const ready=event('loadeddata');
      video.src=document.querySelector('a[href$="right_sidewalk_20s.mp4"]').href;
      await ready;const sought=event('seeked');video.currentTime=173/30;await sought;
      const state=[video.videoWidth,video.videoHeight,video.duration,video.currentTime];
      video.removeAttribute('src');video.load();return state;
    })()`);
    assert.deepEqual(movie.slice(0,3),[1280,796,20]);
    assert.ok(Math.abs(movie[3]-173/30)<.04);
    console.log('Sidewalk comparison movie',movie);
    return;
  }
  await run(`(async()=>{el('vergeJump').click();while(drawing)await nextFrame()})()`);
  for(let k=0;k<600;k++){
    const png=await run(`(async()=>{
      frame=playbackTime(${k});await update();while(drawing)await nextFrame();
      if(el('state').textContent||document.body.dataset.rendered!==String(frame))throw Error('Seek '+frame);
      render(camera(),mode,frame);if(gl.getError())throw Error('WebGL draw failed');
      const cv=document.createElement('canvas');cv.width=view.width;cv.height=H;
      const ctx=cv.getContext('2d');ctx.drawImage(view,0,0);ctx.drawImage(ego,0,0);
      return cv.toDataURL().split(',')[1]
    })()`);
    await writeFile(join(dir,String(k).padStart(3,'0')+'.png'),Buffer.from(png,'base64'));
    if(k%100===0)console.log('Sidewalk frame',k);
  }
}

export async function captureLanes(run,root,passes){
  const initial=await run(`[el('mode').value,view.width,view.height,drivePlayback.sourceSeq.length]`);
  console.log('Startup',initial);
  if(!passes.length){
    assert.deepEqual(initial,['rightRoad',640,360,600]);
    return;
  }
  for(const name of passes){
    assert.ok(['surfaceRoad','smooth','laneRoad','flatRoad','laneFusion','rightRoad'].includes(name));
    const path=join(root,name);
    await mkdir(path,{recursive:true});
    await run(`(async()=>{
      stop();viewerHome();
      el('localRoad').checked=false;
      const menu=el('mode');menu.value='${name==='flatRoad'?'surfaceRoad':name}';
      if(!menu.value)throw Error('Missing lane pass');
      menu.onchange({target:menu});while(drawing)await nextFrame();
      if(view.width!==640||mode!=='smooth'||el('state').textContent)throw Error('Unexpected display');
    })()`);
    if(name==='flatRoad')assert.equal(await run('window.flatAblation'),1);
    for(let k=0;k<600;k++){
      const png=await run(`(async()=>{
        frame=playbackTime(${k});await update();while(drawing)await nextFrame();
        if(el('state').textContent||document.body.dataset.rendered!==String(frame))throw Error('Frame mismatch '+frame);
        render(camera(),mode,frame);const err=gl.getError();if(err)throw Error('GL '+err);
        const cv=document.createElement('canvas');cv.width=W;cv.height=H;
        const ctx=cv.getContext('2d');ctx.drawImage(view,0,0);ctx.drawImage(ego,0,0);
        return cv.toDataURL().split(',')[1];
      })()`);
      await writeFile(join(path,String(k).padStart(3,'0')+'.png'),Buffer.from(png,'base64'));
      if(k%100===0)console.log(name,k);
    }
    console.log(name,'600 frames saved');
  }
}
