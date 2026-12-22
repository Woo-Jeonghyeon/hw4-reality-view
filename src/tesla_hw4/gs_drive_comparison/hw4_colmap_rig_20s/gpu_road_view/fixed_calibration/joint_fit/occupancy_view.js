/* Two independent estimates at the same capture time. Optional, no effect on the chase view. */
window.hw4Space=(()=>{
  'use strict';
  const base=new URL('.',document.currentScript.src);
  const by=id=>document.getElementById(id);
  let pair=null,active=false,pending=null,replay=null,last=0,pointer=null,auto=false;
  let panel,toggle,reference,occupancy,check,overlap;
  const S=200, N=600, unit=.4;
  const colors=['#111922','#30424d','#25443e','#465362','#1b2834','#35414d'];
  const stateColor=['#b3aec8','#4fd3b7','#ffb966'];
  const stateName=['판단 보류','정지','이동'];
  const tone=['시야 밖','지면','잔디·수목','건물·구조물','비어 있음','기타 점유'];
  const raster=document.createElement('canvas');
  raster.width=raster.height=S;
  const pixels=raster.getContext('2d');
  const image=pixels.createImageData(S,S);
  const rgb=color=>[1,3,5].map(i=>parseInt(color.slice(i,i+2),16));
  const palette=colors.concat(stateColor).map(rgb);

  let photos=null,available=null,sourceLoad=null,side,showOverlap,focusFrame=-1,wanted=-1,painting=false;
  const lenses=['왼쪽 필러','전방','오른쪽 필러'];
  function setupCameras(){
    side=document.createElement('aside');
    side.id='spacePhotos';side.hidden=true;
    side.setAttribute('aria-label','같은 촬영 시각의 카메라 원본');
    side.innerHTML=`
      <div class="space-photo-top"><h2>원본 <span id="spacePhotoStamp"></span></h2>
         <label><input type="checkbox" id="spaceMasks">윤곽 겹치기</label>
      </div>
      <div id="spacePhotoStatus" role="status">세 카메라를 불러오는 중…</div>
      <div id="spacePhotoStrip" hidden></div>
      <div id="spacePhotoLegend" hidden>
        <span><i></i>A만</span><span><i></i>B만</span><span><i></i>두 결과가 겹침</span>
      </div>
      <div id="spaceSupport" hidden>
        <strong id="spaceSupportText"></strong>
        <span>분홍 사선은 B가 크게 잡았지만 원본의 차량 검출과 10% 미만으로 겹친 곳이에요. 차량을 놓쳤을 수도 있어요.</span>
      </div>
      <p id="spacePhotoNote">사진의 세로 중앙을 표시해요. 윤곽을 켜면 같은 사진에서 두 방식이 차량으로 본 범위를 비교할 수 있어요.</p>
      <p class="space-depth">짙은 쐐기 모양은 B가 사용한 화각 밖이에요. 가까운 차량끼리 점유 칸이 붙거나 가려진 차량이 빠질 수 있어요.</p>`;
    by('spaceReview').closest('.v-grid').append(side);
    const strip=by('spacePhotoStrip');
    lenses.forEach(title=>{
      const row=document.createElement('div'),label=document.createElement('b');
      const canvas=document.createElement('canvas');
      canvas.width=448;canvas.height=210;
      canvas.setAttribute('aria-label',title+' 촬영 영상');
      label.textContent=title;
      row.append(canvas,label);strip.append(row);
    });
    showOverlap=by('spaceMasks');
    showOverlap.checked=false;
    showOverlap.onchange=()=>{
      by('spacePhotoLegend').hidden=!showOverlap.checked;
      by('spacePhotoNote').textContent=showOverlap.checked?
        'A는 원본에서 검출한 2D 윤곽이에요. B는 차량 점유 칸을 카메라로 다시 투영했어요. 겹침은 실제 거리의 정확도를 보장하지 않아요.':
        '사진의 세로 중앙을 표시해요. 윤곽을 켜면 같은 사진에서 두 방식이 차량으로 본 범위를 비교할 수 있어요.';
      focusFrame=-1;requestImages(last);
    };
  }
  async function cameraData(){
    if(photos||sourceLoad)return;
    try{
      sourceLoad=loadScript('occupancy_cameras.js','hw4OccCameras');
      const data=await sourceLoad;
      if(data?.profile!==replay.profile||data.rig!==pair.rig||data.capture!==pair.capture||
         data.seq.length!==pair.seq.length||data.frames.length!==pair.seq.length||
         data.seq.some((s,i)=>s!==pair.seq[i])||data.width!==448||data.height!==210||
         data.order.join()!=='left_pillar,front,right_pillar'||
         data.models.join()!==replay.models.join()||
         Object.keys(pair.offsets).some(k=>pair.offsets[k]!==data.offsets[k]))
        throw Error('원본의 시각 또는 카메라 정보가 달라요.');
      available=data.active;
      photos=data.frames;
      requestImages(last);
    }catch(error){
      by('spacePhotoStatus').textContent='원본 자료를 확인해 주세요. 지도는 계속 볼 수 있어요.';
    }finally{sourceLoad=null;}
  }
  function bitmap(data,mime){
    const im=new Image();
    im.src='data:image/'+mime+';base64,'+data;
    return im.decode().then(()=>im);
  }
  async function requestImages(k){
    if(!photos||!active)return;
    const key=2*k+Number(showOverlap.checked);
    wanted=key;
    if(painting||key===focusFrame)return;
    painting=true;
    try{
      const [pic,mask]=photos[k];
      const [a,b]=await Promise.all([bitmap(pic,'jpeg'),key%2?bitmap(mask,'png'):null]);
      // Never pair a decoded strip with another exposure. Allow one completed
      // image while playback already requests the next frame with the same mask.
      if(!active||(key!==wanted&&wanted!==key+2))return;
      const strip=by('spacePhotoStrip');
      strip.querySelectorAll('canvas').forEach((canvas,i)=>{
        const label=canvas.nextElementSibling;
        label.textContent=lenses[i]+(available?.[k]?.[i]===false?' · 관측 없음':'');
        const ctx=canvas.getContext('2d',{alpha:false});
        for(const image of b?[a,b]:[a])ctx.drawImage(image,0,210*i,448,210,0,0,448,210);
      });
      by('spacePhotoStamp').textContent='#'+pair.seq[k];
      strip.dataset.frame=k;
      strip.dataset.mask=key%2;
      strip.hidden=false;
      by('spacePhotoStatus').hidden=true;
      focusFrame=key;
      present(k);
    }catch(err){
      if(key===wanted){
        by('spacePhotoStrip').hidden=true;
        by('spacePhotoStatus').hidden=false;
        by('spacePhotoStatus').textContent='이 시점의 원본을 표시할 수 없어요.';
        focusFrame=key;
        present(k);
      }
    }finally{
      painting=false;
      if(active&&wanted!==focusFrame)requestImages(last);
    }
  }
  function flowArrows(ctx,arrows){
    const drawn=[];
    for(const [x,y,vx,vy] of arrows){
      if(drawn.some(([u,v,dx,dy])=>Math.hypot(x-u,y-v)<10&&vx*dx+vy*dy>0))continue;
      arrow(ctx,(x+.5)*N/S,(y+.5)*N/S,vx,vy);
      drawn.push([x,y,vx,vy]);
    }
  }
  function prepare(db){
    pair={seq:db.seq,rig:db.rig,source:db.source,capture:db.capture,offsets:db.offsets,
          bodies:db.bodies,frames:db.fit.frames};
    if(toggle)toggle.disabled=false;
  }
  function loadScript(file='occupancy_replay.js',key='hw4OccPayload'){
    return new Promise((resolve,reject)=>{
      const tag=document.createElement('script');
      tag.src=new URL(file,base).href;
      tag.onload=()=>{
        const value=window[key];
        delete window[key];
        tag.remove();
        resolve(value);
      };
      tag.onerror=()=>{tag.remove();reject(Error('점유 자료를 열 수 없어요.'));};
      document.head.append(tag);
    });
  }
  async function decode(){
    const data=await loadScript();
    if(!data||data.schema!==1||data.side!==S||data.seq.length!==pair.seq.length||
       data.seq.some((s,k)=>s!==pair.seq[k])||['rig','source','capture'].some(k=>pair[k]!==data[k])||
       Object.keys(pair.offsets).some(k=>pair.offsets[k]!==data.offsets[k])||
       [data.counts,data.vectors,data.yaw,pair.frames].some(arr=>arr.length!==pair.seq.length))
      throw Error('두 추정 결과의 촬영 시각 또는 캘리브레이션이 달라요.');
    const bytes=Uint8Array.from(atob(data.payload),x=>x.charCodeAt(0));
    delete data.payload;
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    const unpacked=await new Response(stream).arrayBuffer();
    if(unpacked.byteLength!==pair.seq.length*S*S)throw Error('일부 점유 자료가 빠졌어요.');
    if(crypto.subtle){
      const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',unpacked));
      if(Array.from(hash,x=>x.toString(16).padStart(2,'0')).join('')!==data.sha256)
        throw Error('점유 자료가 손상됐어요.');
    }
    if(data.audit&&data.audit.length!==pair.seq.length)throw Error('대조 자료의 촬영 시각을 확인해 주세요.');
    if(data.probes&&data.probes.length!==pair.seq.length)throw Error('차량별 비교 시각을 확인해 주세요.');
    by('spaceProbe').hidden=!data.probes;
    return {...data,cells:new Uint8Array(unpacked)};
  }
  function makeCars(k){
    const turn=replay.yaw[k],c=Math.cos(turn),s=Math.sin(turn);
    return pair.frames[k].map(row=>{
      const [id,segment,,,,x,y,yaw,vx,vy,,,held,status]=row;
      const [w,h]=pair.bodies[id+'/'+segment].size;
      return {id,key:id+'/'+segment,x,y,yaw,w,h,vx:c*vx-s*vy,vy:s*vx+c*vy,held:!!held,
        state:status==='stopped'?1:status==='moving'?2:0};
    }).filter(p=>Math.abs(p.x)<40&&Math.abs(p.y)<40);
  }
  function mapPoint(x,y){return [(x+40)*N/80,(40-y)*N/80];}
  function grid(c){
    c.save();
    c.lineWidth=1;
    for(let m=-30;m<=30;m+=10){
      const p=(m+40)*N/80+.5;
      c.strokeStyle=m===0?'#b4cfdf55':'#a9cfe421';
      c.beginPath();
      c.moveTo(p,0);c.lineTo(p,N);c.moveTo(0,p);c.lineTo(N,p);c.stroke();
    }
    c.restore();
  }
  function annotate(c){
    c.save();
    c.textAlign='center';c.font='bold 16px "Malgun Gothic", sans-serif';
    c.fillStyle='#0c151fda';
    c.fillRect(N/2-31,8,62,25);
    c.fillStyle='#c2d7e2';
    c.fillText('전방 ↑',N/2,26);
    c.fillStyle='#0c151fda';c.fillRect(9,N-47,94,39);
    c.strokeStyle='#ccdee4';c.lineWidth=2;
    c.beginPath();c.moveTo(18,N-20);c.lineTo(18,N-15);c.lineTo(93,N-15);c.lineTo(93,N-20);c.stroke();
    c.fillStyle='#c2d7e2';c.fillText('10 m',55,N-24);
    c.translate(N/2,N/2);
    c.fillStyle='#f4faff';c.strokeStyle='#06121a';c.lineWidth=2;
    c.beginPath();c.moveTo(0,-20);c.lineTo(9,-8);c.lineTo(9,16);c.lineTo(-9,16);c.lineTo(-9,-8);c.closePath();c.fill();c.stroke();
    c.fillStyle='#253948';c.fillRect(-5,-6,10,12);
    c.restore();
    if(pointer){
      const {x,y}=pointer;
      c.save();c.strokeStyle='white';c.lineWidth=1.8;
      c.beginPath();c.arc(x,y,9,0,2*Math.PI);c.stroke();
      c.beginPath();c.moveTo(x-16,y);c.lineTo(x+16,y);c.moveTo(x,y-16);c.lineTo(x,y+16);c.stroke();
      c.restore();
    }
  }
  function arrow(c,x,y,vx,vy){
    const angle=Math.atan2(-vy,vx);
    const length=Math.min(68,Math.hypot(vx,vy)*.45*N/80);
    if(length<6)return;
    c.save();c.translate(x,y);c.rotate(angle);
    c.lineJoin='round';c.lineCap='round';
    c.beginPath();c.moveTo(0,0);c.lineTo(length,0);
    c.moveTo(length-6,4);c.lineTo(length,0);c.lineTo(length-6,-4);
    c.lineWidth=5;c.strokeStyle='#101923ce';c.stroke();
    c.lineWidth=2.4;c.strokeStyle='#ffcf85';c.stroke();c.restore();
  }
  function cars(c,list,outlines){
    for(const car of list){
      const {x,y,w,h,yaw,state,held}=car;
      const [a,b]=mapPoint(x,y),width=w*N/80,height=h*N/80;
      c.save();c.translate(a,b);c.rotate(yaw);
      c.lineWidth=outlines?1.8:2;
      if(outlines||held)c.setLineDash([4,3]);
      c.strokeStyle=outlines?'#f0f9ffbd':stateColor[state];
      if(!outlines){
        c.fillStyle=stateColor[state]+(held?'29':'70');
        c.fillRect(-width/2,-height/2,width,height);
      }
      c.strokeRect(-width/2,-height/2,width,height);
      if(!outlines){
        c.fillStyle=stateColor[state];
        c.fillRect(-width/2+2,-height/2+3,Math.max(1,width-4),3);
      }
      c.restore();
    }
    if(!outlines)for(const p of list)if(p.state===2)arrow(c,...mapPoint(p.x,p.y),p.vx,p.vy);
  }
  function shade(value,verified){
    if(value<6)return value;
    return 6+(verified?(value-6)%3:Math.floor((value-6)/3));
  }
  let selected='',optionKey='';
  function under(list,x,y){
    return list.find(o=>{
      const c=Math.cos(o.yaw),s=Math.sin(o.yaw),dx=x-o.x,dy=y-o.y;
      return Math.abs(c*dx-s*dy)<o.w/2&&Math.abs(s*dx+c*dy)<o.h/2;
    });
  }
  function highlight(ctx,car){
    const [cx,cy]=mapPoint(car.x,car.y);
    ctx.save();ctx.translate(cx,cy);ctx.rotate(car.yaw);
    const w=car.w*N/80+7,h=car.h*N/80+7;
    if(car.held)ctx.setLineDash([4,3]);
    ctx.strokeStyle='#081218';ctx.lineWidth=4;ctx.strokeRect(-w/2,-h/2,w,h);
    ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(-w/2,-h/2,w,h);
    ctx.restore();
  }
  function probe(k,list,idx,a,b){
    if(!replay.probes)return;
    const choose=by('spacePick'),summary=by('spaceReading');
    const car=list.find(o=>o.key===selected);
    const keys=list.map(o=>o.key).sort((x,y)=>parseInt(x)-parseInt(y));
    if(selected&&!car)keys.unshift(selected);
    const sig=keys.join(',');
    if(optionKey!==sig){
      optionKey=sig;
      choose.replaceChildren(new Option('차량 선택',''));
      for(const key of keys){
        const [id,part]=key.split('/');
        choose.add(new Option('#'+id+(part==='0'?'':' · '+part),key));
      }
    }
    choose.value=selected;
    if(!selected){summary.textContent='A에서 차를 누르면 같은 위치의 B 속도를 확인할 수 있어요.';return;}
    if(!car){summary.textContent='이 시각에는 선택한 차량이 지도에 없어요.';return;}
    highlight(a,car);highlight(b,car);
    const entry=replay.probes[k][car.key];
    const speed=car.state?' '+Math.hypot(car.vx,car.vy).toFixed(1)+' m/s':'';
    const first='A '+stateName[car.state]+speed+(car.held?' (예측)':'');
    if(!entry||!entry[0]){summary.textContent=first+'　·　B 차량 점유 없음';return;}
    const [count,pair]=entry[1+idx];
    const text=pair?pair[0].toFixed(1)+' m/s':'판단 보류';
    summary.textContent=first+'　·　B '+text+'　·　속도 관측 '+count+'/'+entry[0]+'칸';
  }
  function point(canvas,e){
    const rect=canvas.getBoundingClientRect();
    const pixel=v=>Math.min(N-.001,Math.max(0,v*N));
    return {x:pixel((e.clientX-rect.left)/rect.width),y:pixel((e.clientY-rect.top)/rect.height)};
  }
  function inspection(k,ctx){
    const box=by('spaceSupport');
    const row=replay.audit?.[k];
    box.hidden=!row||!showOverlap.checked;
    if(box.hidden)return;
    const [tested,groups]=row;
    const desc=by('spaceSupportText');
    const weight=groups.reduce((sum,g)=>sum+g[2],0);
    const exact=groups.reduce((sum,g)=>sum+g[0],0);
    desc.textContent=groups.length?
      '대조 필요 '+groups.length+' / '+tested+'곳 · 직접 겹침 '+(100*exact/weight).toFixed(1)+'%':
      tested?'검출과 겹침이 약한 곳 없음 · '+tested+'곳 확인':'대조할 만큼 크게 보이는 영역이 없어요.';
    ctx.save();
    const scale=N/S;
    for(const [,,,indices] of groups){
      ctx.fillStyle='#ff75ae';
      for(const cell of indices){
        const u=cell%S,v=Math.floor(cell/S);
        if((u+v)%3===0)ctx.fillRect(u*scale,v*scale,scale,scale);
      }
    }
    ctx.restore();
  }
  function draw(k){
    if(!active||!replay||panel.hidden||k>=pair.frames.length||k<0)return;
    if(photos){
      wanted=2*k+Number(showOverlap.checked);
      if(wanted!==focusFrame){requestImages(k);return;}
    }
    present(k);
  }
  function present(k){
    const list=makeCars(k);
    const a=reference.getContext('2d'),b=occupancy.getContext('2d');
    a.fillStyle='#152430';a.fillRect(0,0,N,N);grid(a);cars(a,list,false);annotate(a);
    const offset=k*S*S,idx=Number(check.checked);
    for(let i=0;i<S*S;i++){
      const col=palette[shade(replay.cells[offset+i],idx)];
      image.data[4*i]=col[0];image.data[4*i+1]=col[1];image.data[4*i+2]=col[2];image.data[4*i+3]=255;
    }
    pixels.putImageData(image,0,0);
    b.imageSmoothingEnabled=false;
    b.drawImage(raster,0,0,N,N);grid(b);
    inspection(k,b);
    if(overlap.checked)cars(b,list,true);
    flowArrows(b,replay.vectors[k][idx]);
    annotate(b);
    probe(k,list,idx,a,b);
    const qty=[0,0,0];
    for(const p of list)qty[p.state]++;
    const info=(arr,suffix)=>['정지 '+arr[1]+suffix,'이동 '+arr[2]+suffix,'보류 '+arr[0]+suffix].join('   ·   ');
    by('spaceACount').textContent=info(qty,'대');
    by('spaceBCount').textContent=info(replay.counts[k][idx],'칸');
    by('spaceStamp').textContent=(k/30).toFixed(2)+'초  /  #'+pair.seq[k];
    by('spaceBasis').textContent=idx?'점유 + 영상 검증':'점유 이동만';
    let note='한 칸 0.4m · 자차 기준 앞뒤와 양옆 40m · 화살표는 자차 움직임을 뺀 이동 방향';
    if(pointer){
      const u=pointer.x/N*S,v=pointer.y/N*S;
      const x=(u-S/2)*unit,y=(S/2-v)*unit;
      const label=shade(replay.cells[offset+Math.floor(v)*S+Math.floor(u)],idx);
      const hit=under(list,x,y);
      const av=hit?'#'+hit.id+' '+stateName[hit.state]+(hit.held?' (예측)':''):'차량 없음';
      const bv=label>=6?'차량 '+stateName[label-6]:tone[label];
      const review=showOverlap.checked&&replay.audit?.[k]?.[1].find(p=>p[3].includes(Math.floor(v)*S+Math.floor(u)));
      const extra=review?' · 원본 검출과 겹침 '+review[0]+'/'+review[2]:'';
      note=(x<0?'왼쪽 ':'오른쪽 ')+Math.abs(x).toFixed(1)+'m · '+(y<0?'후방 ':'전방 ')+Math.abs(y).toFixed(1)+'m   |   A '+av+'   ·   B '+bv+extra;
    }
    by('spacePointer').textContent=note;
    panel.dataset.frame=k;
    panel.dataset.source=pair.seq[k];
    panel.dataset.verified=idx;
  }
  function seek(k){
    const slider=by('time');
    slider.value=k;
    slider.dispatchEvent(new Event('input',{bubbles:true}));
  }
  function close(){
    if(!active)return;
    active=false;pointer=null;panel.hidden=true;side.hidden=true;
    document.querySelector('.v-main').classList.remove('space-open');
    toggle.textContent='차량·점유 비교';
    toggle.setAttribute('aria-pressed','false');
  }
  async function open(){
    if(!pair||!panel)return;
    if(active){close();return;}
    active=true;stop();
    toggle.setAttribute('aria-pressed','true');
    toggle.textContent='3D 화면 복귀';
    panel.hidden=false;
    document.querySelector('.v-main').classList.add('space-open');
    try{
      if(!replay){
        by('spaceStatus').hidden=false;
        by('spaceStatus').textContent='점유 지도 불러오는 중…';
        pending??=decode();
        replay=await pending;
        by('spaceStatus').hidden=true;
        by('spaceBody').hidden=false;
      }
      if(active){side.hidden=false;cameraData();draw(last);}
    }catch(err){
      pending=null;
      by('spaceStatus').hidden=false;
      by('spaceStatus').textContent='점유 지도를 열 수 없어요. '+err.message+' 3D 화면으로 복귀할 수 있어요.';
    }
  }
  function sync(k){
    last=k;
    if(auto&&pair&&panel){auto=false;open();}
    if(active)draw(k);
  }
  function mount(){
    if(!by('vOpen'))return;
    toggle=document.createElement('button');
    toggle.id='spaceToggle';toggle.type='button';
    toggle.textContent='차량·점유 비교';
    toggle.title='같은 촬영 시각에서 차량 추적과 공간 점유를 비교합니다.';
    toggle.setAttribute('aria-pressed','false');toggle.setAttribute('aria-controls','spaceReview');
    toggle.disabled=!pair;
    by('vOpen').prepend(toggle);
    panel=document.createElement('section');
    panel.id='spaceReview';panel.hidden=true;
    panel.setAttribute('aria-label','차량 추적과 점유 지도 비교');
    panel.innerHTML=`
      <div id="spaceStatus" role="status"></div>
      <div id="spaceBody" hidden>
        <div class="space-options">
          <label title="점유 지도에서 구한 이동을 카메라 픽셀 움직임과 대조합니다."><input id="spaceCheck" type="checkbox" checked>영상으로 이동 검증</label>
          <label><input id="spaceOverlap" type="checkbox">B에 A 외곽선 표시</label>
          <span id="spaceStamp"></span>
        </div>
        <div class="space-grids">
          <div><h3><b>A</b> 기존 차량 추적 · 운동 보정</h3>
            <canvas id="spaceA" width="600" height="600" aria-label="차량별 추정 위치와 이동 방향"></canvas>
            <output id="spaceACount"></output></div>
          <div><h3><b>B</b> <span id="spaceBasis">점유 + 영상 검증</span></h3>
            <canvas id="spaceB" width="600" height="600" aria-label="차량 점유 칸과 공간별 추정 속도"></canvas>
            <output id="spaceBCount"></output></div>
        </div>
        <div id="spaceProbe" hidden>
          <select id="spacePick" aria-label="비교할 추적 차량"><option value="">차량 선택</option></select>
          <span id="spaceReading"></span>
        </div>
        <div id="spacePointer"></div>
        <div class="space-options space-bottom">
          <span class="space-colors"><i></i>정지<i></i>이동<i></i>보류</span>
          <button type="button" data-k="210">7초 교행</button>
          <button type="button" data-k="298">9.93초 주차열</button>
          <button type="button" data-k="504">16.8초 가림</button>
        </div>
        <div class="space-footnote">A는 깜빡임 보정과 6카메라 매칭 전 기록이에요. 점선은 예측 위치예요. B 속도는 A 차체 안에서 속도를 추정한 4칸 이상의 중앙값이에요. B가 차량 ID를 추적하지는 않아요.</div>
      </div>`;
    by('vStage').before(panel);
    setupCameras();
    reference=by('spaceA');occupancy=by('spaceB');check=by('spaceCheck');overlap=by('spaceOverlap');
    toggle.onclick=open;
    check.onchange=overlap.onchange=()=>draw(last);
    for(const btn of panel.querySelectorAll('[data-k]'))btn.onclick=()=>{stop();selected='';seek(Number(btn.dataset.k));draw(last);};
    by('spacePick').onchange=e=>{selected=e.target.value;draw(last);};
    for(const canvas of [reference,occupancy]){
      canvas.onclick=e=>{
        if(!replay?.probes||canvas===occupancy&&!overlap.checked)return;
        const p=point(canvas,e),hit=under(makeCars(Number(panel.dataset.frame)),p.x/N*80-40,40-p.y/N*80);
        selected=hit&&selected!==hit.key?hit.key:'';
        draw(last);
      };
      canvas.onpointermove=e=>{pointer=point(canvas,e);draw(last);};
      canvas.onpointerleave=()=>{pointer=null;draw(last);};
    }
    document.addEventListener('keydown',e=>{if(active&&e.key==='Escape')close();});
    document.addEventListener('click',e=>{
      if(active&&e.target.closest('#vViews,#vOrbit,#path_identity,#path_crossing,#path_imm,#path_world,#path_multi,#path_gaps,#pathExamples,#pathExceptions,#vSelect,#vLayers,#vVehicles,#vMore,#vSteps,#vInspect,#combinedRoad'))close();
    },true);
    auto=new URLSearchParams(location.search).get('space')==='1';
    if(auto&&pair&&by('spaceToggle')&&!by('time').disabled&&document.body.dataset.rendered)sync(last);
  }
  document.addEventListener('DOMContentLoaded',mount,{once:true});
  return {prepare,sync};
})();
