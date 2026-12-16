import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';

export async function checkManual(run,call,until,dir) {
  await mkdir(dir,{recursive:true});
  const setSize=(width,height)=>call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false});
  const snap=async(name)=>{
    const {data}=await call('Page.captureScreenshot',{format:'png'});
    await writeFile(join(dir,name+'.png'),Buffer.from(data,'base64'));
  };
  const exec=source=>run(`(()=>{
    const $=s=>document.querySelector(s);
    const go=i=>{let t=$('#alTick');t.value=i;t.dispatchEvent(new Event('input'));};
    const report=()=>[$('#alView').dataset.frame,$('#alStamp').textContent,$('#alScore').textContent,
      $('#alWait').textContent,$('#alView').getContext('webgl2').getError()];
    ${source}
  })()`);
  const awaitTick=async k=>until(async()=>{
    const status=await exec(`return report()`);
    if(status[3]&&!status[3].includes('중'))throw Error('viewer '+status);
    if(status[4])throw Error('WebGL '+status[4]);
    return Number(status[0])===k;
  },120000);
  if(process.argv.includes('--check-combined')){
    await setSize(1280,720);
    const ui=await exec(`const b=$('#combinedRoad');b.click();return [b.offsetWidth,b.offsetHeight];`);
    assert.ok(ui[0]>0&&ui[1]>0);
    await awaitTick(112);
    assert.deepEqual(await exec(`return [$('#alignPanel').classList.contains('combined'),$('#alView').height,
       $('#alMovie').href.endsWith('combined_road_20s.mp4'),$('#alTint').checked]`),[true,252,true,false]);
    await snap('combined_panel');
    await exec("go(599)");
    await awaitTick(599);
    await snap('last_near');
    const names=await exec(`const title=()=>$('#alBefore').textContent;
      const before=title();$('#alPhysical').click();const after=title();$('#alPhysical').click();
      return [before,after,title()]`);
    assert.deepEqual(names,['직전 통합 보정','기존 물리 캘리','직전 통합 보정']);
    await exec("go(112)");await awaitTick(112);
    await exec(`$('#alSingle').click();$('#alTint').click();`);
    await snap('combined_tint');
    await exec(`$('#alTint').click();$('[data-part="2"]').click();go(413);`);
    await awaitTick(413);
    await snap('combined_right');
    await exec(`$('#alSingle').click();$('[data-part="1"]').click();go(44)`);
    await awaitTick(44);
    await snap('combined_left');
    await setSize(390,844);
    await exec(`$('[data-part="0"]').click();`);
    await snap('combined_mobile');
    const size=await exec(`return [$('#alignPanel').scrollWidth,$('#alignPanel').clientWidth]`);
    assert.ok(size[0]<=size[1]+1,JSON.stringify(size));
    await setSize(1280,720);
    await exec(`$('#alReturn').click();$('#alCombine').click();go(599)`);
    await awaitTick(599);
    await exec(`$('#alPlay').click();`);
    await until(async()=>Number((await exec('return report()'))[0])<599);
    await exec(`$('#alPlay').click();go(112);`);
    await awaitTick(112);
    await exec(`$('#alClose').click();`);
    await exec("location.hash='combined-road';");
    await until(()=>exec(`return $('#alignPanel').open&&$('#alignPanel').classList.contains('combined')`));
    await awaitTick(112);
    console.log('Combined mode, separate views, sizes, hash, and loop checked');
    const samples=[];
    for(let start=0;start<600;start+=20){
      const data=await run(`(async()=>{
        const el=id=>document.getElementById('al'+id);
        const cv=el('View'),gl=cv.getContext('webgl2'),p=new Uint8Array(1280*252*4);
        const buf=[];
        for(let k=${start};k<${start+20};k++){
          el('Tick').value=k;el('Tick').dispatchEvent(new Event('input'));
          const t=performance.now();
          while(+cv.dataset.frame!==k){
            if(el('Wait').textContent||performance.now()-t>15000)throw Error('combined frame '+k);
            await new Promise(r=>requestAnimationFrame(r));
          }
          if(cv.height!==252||!el('Stamp').textContent.endsWith('#'+window.hw4ManualProjection.frame[k].seq))throw Error('sync '+k);
          gl.readPixels(0,0,1280,252,gl.RGBA,gl.UNSIGNED_BYTE,p);
          if(gl.getError())throw Error('WebGL readPixels failed');
          for(let i=0;i<2;i++)for(let y=5;y<252;y+=10)for(let x=5;x<640;x+=10){
            const idx=((251-y)*1280+i*640+x)*4;
            buf.push(p[idx+2],p[idx+1],p[idx]);
          }
        }
        let str='';
        for(let i=0;i<buf.length;i+=16384)str+=String.fromCharCode(...buf.slice(i,i+16384));
        return btoa(str);
      })()`);
      samples.push(Buffer.from(data,'base64'));
      if((start+20)%100===0)console.log('Combined readback',start+20);
    }
    await writeFile(join(dir,'combined','near_gpu.bgr'),Buffer.concat(samples));
    return;
  }
  await setSize(1440,920);
  if(process.argv.includes('--direct-manual')){
    assert.equal(await exec("return $('#alignPanel').open"),true);
    console.log('Direct link opened the camera controls');
  }
  const app=await exec(`if(!$('#manualRoad')||!$('#alignPanel'))throw Error('manual control missing');
    const r=$('#manualRoad').getBoundingClientRect();
    const orig=[frame,$('#mode').value];$('#manualRoad').click();return [r.width,r.height,orig]`);
  console.log('button',app);
  await awaitTick(112);
  console.log('initial',await exec('return report()'));
  await snap('manual_desktop');
  for(const [cam,count,k] of [[0,217,60],[1,286,566],[2,406,521]]){
    const status=await exec(`$('[data-lens="${cam}"]').click();$('#alWorst').click();
      return [$('#alTotals').textContent,$('#alWorst').textContent];`);
    console.log(cam,status);
    assert.ok(status[0].includes(count+'/600'));
    await awaitTick(k);
    await snap('worst_'+cam);
  }
  for(const [k,cam] of [[112,0],[112,1],[112,2],[44,0],[217,0],[340,2],[497,1],[521,2],[599,0]]){
    await exec(`$('[data-lens="${cam}"]').click();go(${k});`);
    await awaitTick(k);
    const state=await exec('return report()');
    assert.equal(state[4],0);
    const capture=await exec(`return $('#alView').toDataURL()`);
    await writeFile(join(dir,'gpu_'+k+'_'+cam+'.png'),Buffer.from(capture.split(',')[1],'base64'));
    console.log(k,cam,state[2]);
  }
  await exec("go(112)");
  await awaitTick(112);
  const eq=await exec(`
    const canvas=$('#alView');
    const ctx=canvas.getContext('webgl2');
    const diff=()=>{
      const x=new Uint8Array(canvas.width*canvas.height*4);
      ctx.readPixels(0,0,canvas.width,canvas.height,ctx.RGBA,ctx.UNSIGNED_BYTE,x);
      let n=0;for(let i=0;i<x.length;i+=4)if(i%(4*canvas.width)<2560&&Math.abs(x[i]-x[i+2560])>3)n++;
      return n;
    };
    const n=[];
    for(const c of [0,1,2]){
      $('[data-lens="'+c+'"]').click();
      $('#alZero').click();
    }
    for(const c of [0,1,2]){
      $('[data-lens="'+c+'"]').click();n.push(diff());
    }
    for(const c of [0,1,2]){
      $('[data-lens="'+c+'"]').click();$('#alDefault').click();n.push(diff());
    }
    const f=$('[data-field="dx"]'),original=f.value;
    f.value=-15;f.dispatchEvent(new Event('input'));const changed=diff();
    $('#alDefault').click();if(f.value!==original)throw Error('restore failed');
    $('#alGuide').click();
    const visible=$('#alOverlay').getContext('2d').getImageData(0,0,1280,268).data.some(v=>v>0);
    $('#alGuide').click();
    return [n,changed,visible,ctx.getError()];`);
  console.log('equal-zero, reset, slider, guide, gl',eq);
  assert.deepEqual(eq[0].slice(0,3),[0,0,0]);
  assert.ok(eq[0].slice(3).every(n=>n>50));
  assert.ok(eq[1]!==eq[0][5]&&!eq[2]&&!eq[3]);
  await exec(`$('[data-lens="0"]').click();$('#alVertex').click()`);
  await awaitTick(379);
  console.log('V1',await exec("return report()"));
  await snap('manual_v');
  for(const k of [389,398,407,415,424]) {
    await exec("$('#alVertex').click()");
    await awaitTick(k);
  }
  const valid=await exec(`
    go(112);
    const range=$('[data-field="dx"]');
    range.value=-4; range.dispatchEvent(new Event('input'));
    return range.value;`);
  await awaitTick(112);
  const setProfile=ok=>exec(`const f=$('#alFile'), transfer=new DataTransfer();
    const p=window.hw4ManualProjection;
    const data=JSON.stringify({inputs:${ok?'p.inputs':'{}'},adjustments:p.params,previewFrame:112});
    transfer.items.add(new File([data],'check.json',{type:'application/json'}));f.files=transfer.files;
    return f.onchange().then(()=>Number($('[data-field="dx"]').value));`);
  assert.equal(await setProfile(false),Number(valid));
  assert.equal(await setProfile(true),await exec("return window.hw4ManualProjection.params.left_repeater.dx"));
  await awaitTick(112);
  const ruler=await exec(`
    $('#alRuler').click();
    const view=$('#alView');
    const b=view.getBoundingClientRect();
    for(const [x,y] of [[.32,.1],[.25,.3]]){
      view.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:b.x+b.width*x,clientY:b.y+b.height*y}));
    }
    const ctx=$('#alOverlay').getContext('2d');
    const get=x=>ctx.getImageData(x,0,640,view.height).data;
    const a=get(0),c=get(640);
    return [$('#alScore').textContent,a.some(v=>v>0),a.filter((v,i)=>Math.abs(v-c[i])>3).length];`);
  console.log('drawn guide',ruler);
  assert.ok(ruler[1]&&ruler[2]<15);
  await snap('manual_ruler');
  await exec(`$('#alRuler').click();$('[data-detail="0"]').click();`);
  const data=await exec(`return $('#alView').toDataURL()`);
  await writeFile(join(dir,'gpu_full.png'),Buffer.from(data.split(',')[1],'base64'));
  await setSize(1280,720);
  await snap('manual_laptop');
  await setSize(390,800);
  const mobile=await exec("return [$('#alignPanel').clientWidth,$('#alignPanel').scrollWidth]");
  console.log('mobile width',mobile);
  await snap('manual_mobile');
  await setSize(1440,920);
  await exec("go(597)");
  await awaitTick(597);
  await exec("$('#alPlay').click()");
  await until(()=>exec("return Number($('#alView').dataset.frame)<450"));
  const final=await exec(`$('#alPlay').click();const stamp=report();$('#alClose').click();
    return [stamp,[frame,$('#mode').value],$('#alignPanel').open];`);
  console.log('loop, underlying state, dialog',final);
  assert.deepEqual(final[1],app[2]);assert.ok(!final[2]);
  await exec("$('#manualRoad').click();go(112)");
  await awaitTick(112);
  console.log('Manual calibration controls checked');
  if(process.argv.includes('--all-manual'))await scanAll(run,dir);
  // Compare the new side camera independently after any legacy pixel scan.
  await exec("location.hash='manual-right';");
  await awaitTick(413);
  const evalRR=()=>exec(`return [$('#alTotals').textContent,$('#alScore').textContent,$('#alWait').textContent,
      $('[data-lens="3"]').getAttribute('aria-pressed'),$('#alView').getContext('webgl2').getError()];`);
  const importedRR=await evalRR();
  // The imported legacy profile has the recent anchor and no repeater data.
  assert.ok(importedRR[0].includes('11.6 → 1.8'));
  await exec(`$('[data-rig="first"]').click()`);
  const initialRR=await evalRR();
  console.log('right repeater',initialRR);
  assert.ok(initialRR[0].includes('20.1 → 1.4')&&initialRR[1].includes('20.1 → 1.2'));
  assert.deepEqual(initialRR.slice(2),['','true',0]);
  await snap('right_repeater');
  await setSize(1280,720);
  await snap('right_repeater_laptop');
  await setSize(390,800);
  const widthPair=await exec("return [$('#alignPanel').clientWidth,$('#alignPanel').scrollWidth]");
  console.log('right repeater mobile',widthPair);
  assert.ok(widthPair[1]<=widthPair[0]+1);
  await setSize(1440,920);
  for(const [name,med] of [['physical','15.7 → 1.1'],['recent','11.6 → 1.8'],['first','20.1 → 1.4']]){
    await exec(`$('[data-rig="${name}"]').click();`);
    assert.ok((await evalRR())[0].includes(med),name);
  }
  const delta=await exec(`
    const cv=$('#alView'),g=cv.getContext('webgl2');
    const diff=()=>{const b=new Uint8Array(cv.width*cv.height*4);g.readPixels(0,0,cv.width,cv.height,g.RGBA,g.UNSIGNED_BYTE,b);
      let n=0;for(let i=0;i<b.length;i+=4)if(i%(cv.width*4)<2560&&Math.abs(b[i]-b[i+2560])>4)n++;
      return n;};
    $('#alZero').click();const z=diff();$('#alDefault').click();const a=diff();$('[data-detail="0"]').click();
    const b=diff();$('#alZero').click();const c=diff();$('#alDefault').click();$('[data-detail="1"]').click();
    return [z,a,b,c,g.getError()];`);
  console.log('right zero and restored',delta);
  assert.ok(delta[0]===0&&delta[1]>500&&delta[2]>50&&delta[3]===0&&!delta[4]);
  for(const k of [37,413,507]){
    await exec(`$('[data-at="${k}"]').click()`);await awaitTick(k);
    const img=await exec('return $("#alView").toDataURL()');
    await writeFile(join(dir,'gpu_rr'+k+'.png'),Buffer.from(img.split(',')[1],'base64'));
  }
  for(const k of [538,542,578,37,402,404,408,413,418,420,423,425,429,435,439,469,507]){
    await exec("$('#alMatch').click()");await awaitTick(k);
    const s=await evalRR();assert.ok(s[1].includes('px')&&s[4]===0);
  }
  console.log('All right-side points, locked pillar, and presets checked');
  if(process.argv.includes('--all-manual')){
    // Fixed sampler on both 640x325 panels. Compare with native cuts in the saved MP4 later.
    const out=[];
    await exec(`if($('#alGuide').checked)$('#alGuide').click();`);
    for(let start=0;start<600;start+=20){
      const bytes=await run(`(async()=>{
        const el=id=>document.getElementById('al'+id);
        const cv=el('View'),gl=cv.getContext('webgl2'),p=new Uint8Array(cv.width*cv.height*4),data=[];
        const frame=()=>new Promise(r=>requestAnimationFrame(r));
        for(let k=${start};k<${start+20};k++){
          el('Tick').value=k;el('Tick').dispatchEvent(new Event('input'));
          const since=performance.now();
          while(+cv.dataset.frame!==k){
            if(el('Wait').textContent||performance.now()-since>20000)throw Error('RR '+k);
            await frame();
          }
          if(cv.height!==325||!el('Stamp').textContent.endsWith('#'+window.hw4ManualProjection.frame[k].seq))throw Error('sync '+k);
          gl.readPixels(0,0,1280,325,gl.RGBA,gl.UNSIGNED_BYTE,p);
          if(gl.getError())throw Error('readPixels '+k);
          for(let i=0;i<2;i++)for(let y=5;y<325;y+=10)for(let x=5;x<640;x+=10){
            const pos=((324-y)*1280+i*640+x)*4;
            data.push(p[pos+2],p[pos+1],p[pos]);
          }
        }
        let binary='';
        for(let i=0;i<data.length;i+=16384)binary+=String.fromCharCode(...data.slice(i,i+16384));
        return btoa(binary);
      })()`);
      out.push(Buffer.from(bytes,'base64'));
      if(!((start+20)%100))console.log('RR check',start+20);
    }
    await writeFile(join(dir,'gpu_verify','right_view.bgr'),Buffer.concat(out));
  }
}

// Read every registered screen at the original 640 x 360 scale. This is a
// correctness run with synchronous readback, not a frame-rate measurement.
async function scanAll(run,dir) {
  const stride=6;
  const info=await run(`(async()=>{
    const y=id=>document.getElementById(id),p=window.hw4ManualProjection;
    if(y("alGuide").checked)y("alGuide").click();
    y("alRuler").ariaPressed==="true"&&y("alRuler").click();
    const cv=y("alView"),gl=cv.getContext("webgl2");
    function click(sel,idx){
      const b=document.querySelector('[data-'+sel+'="'+idx+'"]');
      if(!b)throw Error(sel);
      if(b.getAttribute('aria-pressed')!=='true')b.click();
    }
    const wait=()=>new Promise(resolve=>requestAnimationFrame(resolve));
    window.hw4VerifyFrame=async k=>{
      const tick=y("alTick");
      tick.value=k;tick.dispatchEvent(new Event('input'));
      let start=performance.now();
      while(Number(cv.dataset.frame)!==k){
        if(performance.now()-start>15000||y('alWait').textContent)throw Error('stuck at '+k);
        await wait();
      }
      if(!y("alStamp").textContent.endsWith('#'+p.frame[k].seq))throw Error("sequence mismatch "+k);
      const step=${stride},out=[];
      function read(id,mag,rows){
        const width=cv.width,height=cv.height;
        if(width!==1280||mag*rows!==height)throw Error('size '+id+' '+k+' '+height);
        const pixels=new Uint8Array(width*height*4);
        gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
        const error=gl.getError();
        if(error!==0)throw Error('GPU '+error);
        for(let h=0;h<2;h++)for(let v=2;v<rows;v+=step)for(let x=2;x<640/mag;x+=step){
          const pos=4*((height-1-v*mag)*width+x*mag+h*640);
          for(let c=2;c>=0;c--){
            const i=pos+c;
            const val=mag===1?pixels[i]:Math.round((pixels[i]+pixels[i+4]+pixels[i-4*width]+pixels[i-4*width+4])/4);
            out.push(val);
          }
        }
      }
      if(k%2===0){
        click('detail',0);read(0,1,248);
        click('lens',0);click('detail',1);read(1,2,224);
        click('lens',1);read(2,2,134);
        click('lens',2);read(3,2,134);
      }else{
        click('lens',2);click('detail',1);read(3,2,134);
        click('lens',1);read(2,2,134);
        click('lens',0);read(1,2,224);
        click('detail',0);read(0,1,248);
      }
      let binary='';
      for(let i=0;i<out.length;i+=16384)binary+=String.fromCharCode(...out.slice(i,i+16384));
      return btoa(binary);
    };
    return {params:p.params,inputs:p.inputs,frames:p.frame.map(f=>f.seq)};
  })()`);
  const folder=join(dir,'gpu_verify');
  await mkdir(folder,{recursive:true});
  const resumable=process.argv.includes('--resume-manual');
  const count=process.argv.includes('--sample-manual')?8:600;
  const began=Date.now();
  let bytes=0;
  for(let k=0;k<count;k++){
    const file=join(folder,k+'.bgr');
    if(resumable){
      const {stat}=await import('node:fs/promises');
      if((await stat(file).catch(()=>null))?.size>0)continue;
    }
    const payload=await run('window.hw4VerifyFrame('+k+')');
    const raw=Buffer.from(payload,'base64');
    assert.ok(raw.length>21000);
    await writeFile(file,raw);bytes+=raw.length;
    if((k+1)%20===0||k===0)console.log('GPU check',k+1,Math.round((Date.now()-began)/1000)+'s');
  }
  await writeFile(join(folder,'manifest.json'),JSON.stringify({...info,count,stride,bytes}));
  console.log('Read back',count,'frames per view,',bytes,'bytes');
}
