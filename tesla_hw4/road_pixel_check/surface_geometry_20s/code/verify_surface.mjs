import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

export async function verifySurface(run,folder){
  await mkdir(folder,{recursive:true});
  const ready=await run(`[usesObservedSurface(),!!observedSurface,view.width,ego.width,el('extraView').open]`);
  assert.deepEqual(ready,[true,true,640,640,false]);
  for(const k of [0,30,64,89,127,173,210,255,298,334,390,451,510,555,598,599]){
    const result=await run(`(async()=>{
      stop();viewerHome();at(playbackTime(${k}));while(drawing)await nextFrame();
      if(el('state').textContent||document.body.dataset.rendered!==String(frame))throw Error('Surface render failed');
      const c=camera();
      gl.viewport(0,0,W,H);gl.clearColor(22/255,21/255,17/255,1);gl.clear(gl.COLOR_BUFFER_BIT);
      observedSurface.draw(c,frame,0,1,false);
      const photo=view.toDataURL().split(',')[1];
      render(c,mode,frame);const err=gl.getError();if(err)throw Error('WebGL '+err);
      let preview;
      if(${k}===599){
        const cv=document.createElement('canvas');cv.width=W;cv.height=H;
        const ctx=cv.getContext('2d');ctx.drawImage(view,0,0);ctx.drawImage(ego,0,0);
        preview=cv.toDataURL().split(',')[1];
      }
      return {photo,preview};
    })()`);
    await writeFile(join(folder,k+'.png'),Buffer.from(result.photo,'base64'));
    if(result.preview)await writeFile(join(folder,'last-composite.png'),Buffer.from(result.preview,'base64'));
  }
  const rotated=await run(`(async()=>{
    el('surfaceEnd').click();while(drawing)await nextFrame();
    if(playbackIndex(frame)!==599)throw Error('Final time mismatch');
    const composite=()=>{render(camera(),mode,frame);return view.toDataURL()};
    const initial=composite();
    orbitTo(az+Math.PI/2);await update();const side=composite();
    orbitTo(az+Math.PI/2);await update();const rear=composite();
    viewerHome();await update();const home=composite();
    sourceCamera.value='left_pillar';sourceCamera.onchange();while(drawing)await nextFrame();
    if(!usesObservedSurface()||sourceCanvas.dataset.frame!=='599')throw Error('Pillar sync');
    viewerHome();await update();el('play').click();await new Promise(ok=>setTimeout(ok,900));stop();
    await update();while(drawing)await nextFrame();
    if(playbackIndex(frame)===599||el('state').textContent||gl.getError())throw Error('Playback wrap');
    return [view.width,initial!==side,side!==rear,home===initial,playbackIndex(frame)];
  })()`);
  assert.deepEqual(rotated.slice(0,4),[640,true,true,true]);
  console.log('Single default, 16 ground frame exports, orbit, source camera, playback and loop verified',rotated);
}
