import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

export async function captureHeight(run,root,mini){
  assert.ok(await run("Boolean(el('heightJump'))"),'Missing same-time photo height comparison');
  const dir=join(root,'height_frames');
  await mkdir(dir,{recursive:true});
  const test=await run(`(async()=>{
    el('heightJump').click();while(drawing)await nextFrame();
    const state=[el('mode').value,playbackIndex(frame),view.width,el('state').textContent];
    const panel=offset=>{
      render(camera(),mode,frame);
      const c=document.createElement('canvas');c.width=W;c.height=H;
      const ctx=c.getContext('2d');ctx.drawImage(view,-offset,0);
      return ctx.getImageData(0,0,W,H).data;
    };
    const delta=(a,b)=>a.reduce((n,v,i)=>n+(Math.abs(v-b[i])>3),0);
    let total=0,road=0,verge=0,at173;
    for(const k of [50,59,89,173,215,254,280,293,300,473,495,506,573]){
      frame=playbackTime(k);await update();while(drawing)await nextFrame();
      const before=panel(0),after=panel(W);
      total+=delta(before,after);
      const realVerge=drawVerge;
      try{
        drawVerge=(c,i,x,s)=>realVerge(c,i,x,s,false);
        const onlyRoad=panel(W);
        road+=delta(before,onlyRoad);
        verge+=delta(onlyRoad,after);
        if(k===173)at173=[delta(before,onlyRoad),delta(onlyRoad,after)];
      }finally{drawVerge=realVerge}
      el('heightOn').click();while(drawing)await nextFrame();
      if(delta(panel(0),before)>0||delta(panel(W),before)>0)throw Error('Height off mismatch '+k);
      el('heightOn').click();while(drawing)await nextFrame();
      if(delta(panel(W),after)>0||gl.getError())throw Error('Height toggle '+k);
    }
    return {state,total,road,verge,at173};
  })()`);
  assert.deepEqual(test.state,['laneAB',173,1280,'']);
  assert.ok(test.total>0,'No measured height reached the GPU');
  assert.ok(test.road>0&&test.verge>0,'Missing geometry in one of the passes '+JSON.stringify(test));
  console.log('Height on/off repeatability',test);
  if(mini)return;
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
    if(k%100===0)console.log('Height frame',k);
  }
}
