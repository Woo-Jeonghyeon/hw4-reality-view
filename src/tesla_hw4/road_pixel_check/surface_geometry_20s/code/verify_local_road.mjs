import assert from 'node:assert/strict';
import {writeFile} from 'node:fs/promises';
import {join} from 'node:path';

export async function verifyLocalRoad(run,folder){
  const coverage=await run(`(()=>{
    stop();viewerHome();
    if(!el('localRoad').checked || !localRoadLayer)throw Error('Local road layer is not active');
    window.roadSnapshot=()=>{
      render(camera(),mode,frame);
      const cv=document.createElement('canvas');cv.width=view.width;cv.height=H;
      const ctx=cv.getContext('2d',{willReadFrequently:true});ctx.drawImage(view,0,0);ctx.drawImage(ego,0,0);
      if(gl.getError())throw Error('WebGL error');return ctx;
    };
    return Array.from({length:600},(_,i)=>localRoadLayer.count(i));
  })()`);
  assert.equal(coverage[0],0);assert.ok(coverage.some(n=>n>0));
  const ticks=[...new Set([...Array.from({length:55},(_,i)=>i*11),78,150,210,255,298,321,390,447,510,599])].sort((a,b)=>a-b);
  const checks=[];let most=-1,example;
  for(const camera of ['chase','left_pillar','right_pillar','front']){
    for(const k of ticks){
      const shot=await run(`(async()=>{
        el('mode').value=mode='smooth';sourceCamera.value='${camera}';
        frame=playbackTime(${k});await update();while(drawing)await nextFrame();
        if(el('state').textContent||document.body.dataset.rendered!==String(frame))throw Error('Wrong frame');
        if(sourceCamera.value!=='chase' && sourceCanvas.dataset.frame!==String(${k}))throw Error('Source index mismatch');
        el('localRoad').checked=false;const off=roadSnapshot();
        el('localRoad').checked=true;const on=roadSnapshot();
        const a=off.getImageData(0,0,W,H).data,b=on.getImageData(0,0,W,H).data;
        const measured=localRoadLayer;
        let flat;
        if(sourceCamera.value!=='chase' && measured.count(${k})){
          try{
            localRoadLayer={...measured,draw:(...args)=>measured.draw(...args,0)};
            flat=roadSnapshot().getImageData(0,0,W,H).data;
          }finally{localRoadLayer=measured}
        }
        const diff=[],heightDiff=[];let energy=0;
        for(let i=0;i<a.length;i+=4){
          const amount=Math.max(...[0,1,2].map(j=>Math.abs(a[i+j]-b[i+j])));
          if(amount){diff.push(i/4,a[i],a[i+1],a[i+2],b[i],b[i+1],b[i+2]);energy+=amount}
          if(flat && (flat[i]!==b[i]||flat[i+1]!==b[i+1]||flat[i+2]!==b[i+2]))
            heightDiff.push(i/4,flat[i],flat[i+1],flat[i+2],b[i],b[i+1],b[i+2]);
        }
        const result={diff,energy,heightDiff};
        if(sourceCamera.value==='chase' && energy>${most} && energy>0){
          result.off=off.canvas.toDataURL().split(',')[1];result.on=on.canvas.toDataURL().split(',')[1];
        }
        return result;
      })()`);
      const changed=shot.diff.length/7;
      if(!coverage[k])assert.equal(changed,0);
      if(camera==='chase'&&shot.energy>most&&shot.on){
        most=shot.energy;example={k,changed,energy:most};
        for(const key of ['off','on'])await writeFile(join(folder,'local_road_'+key+'.png'),Buffer.from(shot[key],'base64'));
      }
      checks.push({camera,k,changed,energy:shot.energy,diff:camera==='chase'?[]:shot.diff,heightDiff:shot.heightDiff});
    }
  }
  assert.ok(example && most>100);
  for(const cam of ['left_pillar','right_pillar'])assert.ok(checks.some(r=>r.camera===cam&&r.changed>0));
  const split=await run(`(async()=>{
    stop();viewerHome();sourceCamera.value='chase';const k=${example.k};frame=playbackTime(k);
    el('mode').value=mode='smooth';await update();while(drawing)await nextFrame();
    const pixels=ctx=>ctx.getImageData(0,0,ctx.canvas.width,H).data;
    el('localRoad').checked=false;const a=pixels(roadSnapshot());
    el('localRoad').checked=true;const b=pixels(roadSnapshot());
    const select=el('mode');select.value='localRoadAB';select.onchange({target:select});
    while(drawing)await nextFrame();
    if(view.width!==2*W||!el('localRoad').disabled)throw Error('Comparison mode not active');
    const p=pixels(roadSnapshot());let max=0,skipped=0;
    for(let y=0;y<H;y++)for(let x=0;x<W;x++)for(let j=0;j<3;j++){
      const i=4*(y*W+x)+j,l=4*(2*y*W+x)+j;
      const d=Math.max(Math.abs(a[i]-p[l]),Math.abs(b[i]-p[l+4*W]));
      max=Math.max(max,d);if(d>1)skipped++;
    }
    select.value='gs';select.onchange({target:select});while(drawing)await nextFrame();
    el('localRoad').checked=false;const g=pixels(roadSnapshot());
    el('localRoad').checked=true;const h=pixels(roadSnapshot());
    const gsSame=g.every((v,i)=>v===h[i]);
    el('localRoadJump').click();while(drawing)await nextFrame();
    if(playbackIndex(frame)!==253||!isLocalPair(mode))throw Error('Example jump failed');
    const checksum=[];
    for(const angle of [0,Math.PI/2,Math.PI/2]){
      orbitTo(az+angle);await update();while(drawing)await nextFrame();
      const data=pixels(roadSnapshot());let sample=0;
      for(let i=0;i<data.length;i+=188)sample+=data[i];
      checksum.push(sample);
    }
    sourceCamera.value='left_pillar';sourceCamera.onchange();while(drawing)await nextFrame();
    if(!isLocalPair(mode)||sourceCanvas.dataset.frame!=='253')throw Error('Source comparison failed');
    el('localRoadJump').click();while(drawing)await nextFrame();
    const start=frame;startPlayback();await new Promise(ok=>setTimeout(ok,350));stop();await update();
    while(drawing)await nextFrame();roadSnapshot();
    return {max,componentsOverOne:skipped,gsSame,checksum,advanced:frame!==start};
  })()`);
  await writeFile(join(folder,'local_road_probe.json'),JSON.stringify({coverage,checks,example,split}));
  assert.ok(split.gsSame && split.advanced);
  assert.equal(split.componentsOverOne,0);assert.equal(new Set(split.checksum).size,3);
  console.log('Source and chase checks',checks.length,'covered ticks',coverage.filter(Boolean).length,'chase example',example,'same-camera split',split);
}
