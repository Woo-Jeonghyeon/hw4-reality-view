/* Optional model review uses saved outputs only. It never writes tracker settings. */
(() => {
  'use strict';
  const by=id=>document.getElementById(id);
  const root=by('vInspect');
  if (!root) return;
  const folder=new URL('.',document.currentScript.src);
  const button=document.createElement('button');
  button.type='button';
  button.id='detReview';
  button.textContent='차량 탐지 비교  ·  원본과 YOLO26';
  button.title='6개 카메라에서 3D 추정 전의 검출 결과를 비교합니다.';
  root.append(button);
  let modal,video,data,loading,cam=1,k=0,pending=-1,shown=-1;
  const cameras=['왼쪽 필러','전방','오른쪽 필러','왼쪽 리피터','후방','오른쪽 리피터'];
  const palette={2:'#55e8cb',3:'#f19fdb',5:'#85b5ff',7:'#ffbb60'};
  const presets=[[37,0,'1.23초 픽업'],[195,0,'6.50초 진입'],[270,4,'9초 후방'],[424,1,'14.13초 검은 차']];
  const panels=[['raw','카메라 원본'],['n','YOLO26n'],['s','YOLO26s'],['m','YOLO26m']];
  const clamp=i=>Math.max(0,Math.min(599,i));
  function bindUI(){
    const css=document.createElement('link');
    css.rel='stylesheet';
    css.href=new URL('detection_review.css',folder);
    document.head.append(css);
    modal=document.createElement('dialog');
    modal.id='detViewer';
    modal.setAttribute('aria-labelledby','detHeading');
    modal.innerHTML=`
      <div class="dvTitle">
        <h2 id="detHeading">차량 탐지 비교</h2><span>추적 전 · 같은 시각의 저장 결과</span>
        <div class="dvTags"><b style="color:#55e8cb">승용 · SUV</b><b style="color:#ffbb60">트럭</b><b style="color:#85b5ff">버스</b><b style="color:#f19fdb">이륜차</b></div>
        <button type="button" id="detClose" aria-label="비교 닫기">닫기 ×</button>
      </div>
      <div class="dvOptions">
        <select aria-label="원본 카메라" id="detCamera">${cameras.map((c,i)=>`<option value="${i}">${c}</option>`).join('')}</select>
        ${presets.map(([t,,label])=>`<button type="button" data-dv="${t}">${label}</button>`).join('')}
        <label><input type="checkbox" checked id="detMask">마스크</label>
        <label><input type="checkbox" checked id="detConf">점수</label>
      </div>
      <div id="detWait" role="status">원본과 세 모델의 결과를 읽는 중…</div>
      <div class="dvPanels">
        ${panels.map(([key,label])=>`<figure><figcaption>${label}<span id="detCount${key}"></span></figcaption><canvas width="640" height="416" aria-label="${label}" id="detFrame${key}"></canvas></figure>`).join('')}
      </div>
      <div class="dvBottom">
        <button type="button" id="detPlay">재생</button>
        <button type="button" id="detPrev" aria-label="이전 프레임">‹</button>
        <button type="button" id="detNext" aria-label="다음 프레임">›</button>
        <input id="detTime" type="range" min="0" max="599" step="1" value="0" aria-label="탐지 시각">
        <output id="detClock"></output>
        <button type="button" id="detReturn">이 시각을 3D로 보기</button>
      </div>
      <div class="dvHelp">640 × 416 입력  ·  신뢰도 24% 초과  ·  숫자는 검출 점수(%)  ·  정차와 주차 여부는 판정하지 않음</div>
    `;
    document.body.append(modal);
    video=document.createElement('video');
    video.muted=true;
    video.playsInline=true;
    video.preload='auto';
    video.hidden=true;
    modal.append(video);
    video.onplaying=()=>{by('detPlay').textContent='일시정지';};
    video.onpause=()=>{by('detPlay').textContent='재생';};
    video.onended=()=>seek(599);
    video.onseeked=()=>{
      if(video.seeking)return;
      const i=clamp(Math.floor(video.currentTime*30+.0001));
      if(pending>=0 && i!==pending)return;
      pending=-1;
      draw(i);
    };
    by('detPlay').onclick=async()=>{
      if(!video.paused){video.pause();return;}
      if(!data||video.readyState<2)return;
      if(k>=599)seek(0);
      try{await video.play()}catch(e){if(e.name!=='AbortError')fail();}
    };
    by('detClose').onclick=()=>modal.close();
    by('detReturn').onclick=()=>{
      const target=by('time');
      if(target.disabled)return;
      modal.close();
      target.value=k;
      target.dispatchEvent(new Event('input',{bubbles:true}));
    };
    by('detTime').oninput=e=>seek(+e.target.value);
    by('detCamera').onchange=e=>{cam=+e.target.value;draw(k);};
    for(const id of ['detMask','detConf'])by(id).onchange=()=>draw(k);
    for(const [t,c] of presets)modal.querySelector('[data-dv="'+t+'"]').onclick=()=>{
      cam=c;by('detCamera').value=cam;seek(t);
    };
    by('detPrev').onclick=()=>seek(k-1);
    by('detNext').onclick=()=>seek(k+1);
    modal.onkeydown=e=>{
      if(['INPUT','SELECT'].includes(e.target.tagName))return;
      if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
        e.preventDefault();seek(k+(e.key==='ArrowLeft'?-1:1));
      }
    };
    modal.onclose=()=>{video.pause();button.focus();};
  }
  function load(){
    const ann=new Promise((ok,bad)=>{
      if(window.hw4DetectionBoxes)return ok(window.hw4DetectionBoxes);
      const s=document.createElement('script');
      s.src=new URL('detection_boxes.js',folder);
      s.onload=()=>window.hw4DetectionBoxes?ok(window.hw4DetectionBoxes):bad();
      s.onerror=bad;
      document.head.append(s);
    });
    const movie=new Promise((ok,bad)=>{
      video.onloadeddata=ok;
      video.onerror=bad;
      video.src=new URL('detector_inputs.mp4',folder);
      video.load();
    });
    return Promise.all([ann,movie]).then(([db])=>{
      if(db.seq.length!==600||video.videoWidth!==1920||video.videoHeight!==832)throw Error('wrong input');
      data=db;
    });
  }
  function overlay(ctx,boxes){
    const mask=by('detMask').checked,conf=by('detConf').checked;
    ctx.lineWidth=1.25;
    for(const [cls,score,l,t,r,b,...poly] of boxes){
      ctx.strokeStyle=palette[cls];
      if(mask&&poly.length>=6){
        ctx.beginPath();
        for(let j=0;j<poly.length;j+=2)ctx.lineTo(poly[j],poly[j+1]);
        ctx.closePath();
        ctx.fillStyle=palette[cls]+'44';ctx.fill();ctx.stroke();
      }
      ctx.strokeRect(l+.5,t+.5,r-l-1,b-t-1);
    }
    if(!conf)return;
    ctx.font='bold 14px system-ui';
    ctx.textAlign='center';
    const labels=[];
    for(const [cls,score,l,t,r,b] of boxes){
      let x=Math.min(622,Math.max(18,(l+r)/2)),y=t>19?t-19:b+1;
      y=Math.min(398,y);
      while(y>18 && labels.some(([a,d])=>Math.abs(x-a)<32&&Math.abs(y-d)<18))y-=18;
      labels.push([x,y]);
      if(y<t-20){
        ctx.strokeStyle=palette[cls];ctx.beginPath();ctx.moveTo(x,y+17);ctx.lineTo(x,t);ctx.stroke();
      }
      ctx.fillStyle='#0c171dee';ctx.fillRect(x-15,y,30,17);
      ctx.fillStyle=palette[cls];ctx.fillText(Math.round(score/10),x,y+13);
    }
  }
  function draw(i){
    if(!modal.open||!data||video.seeking||video.readyState<2||pending>=0)return;
    k=clamp(i);
    shown=k;
    for(const [key] of panels){
      const ctx=by('detFrame'+key).getContext('2d');
      ctx.drawImage(video,(cam%3)*640,Math.floor(cam/3)*416,640,416,0,0,640,416);
      if(key==='raw')by('detCountraw').textContent=cameras[cam];
      else{
        const boxes=data.models[key][k][cam];
        overlay(ctx,boxes);
        by('detCount'+key).textContent=boxes.length+'개';
      }
    }
    by('detWait').hidden=true;
    by('detTime').value=k;
    by('detClock').textContent=(k/30).toFixed(2)+'초  ·  #'+data.seq[k];
    by('detReturn').disabled=by('time').disabled;
    by('detPrev').disabled=k===0;
    by('detNext').disabled=k===599;
    modal.dataset.frame=k;
    modal.dataset.camera=cam;
  }
  function seek(i){
    video.pause();
    k=clamp(i);
    by('detTime').value=k;
    if(!data)return;
    pending=k;
    video.currentTime=(k+.35)/30;
  }
  function playback(){
    if(!modal.open)return;
    if(!video.paused&&!video.seeking&&pending<0){
      const frame=clamp(Math.floor(video.currentTime*30+.0001));
      if(frame!==shown)draw(frame);
    }
    requestAnimationFrame(playback);
  }
  function fail(){
    by('detWait').hidden=false;
    by('detWait').textContent='탐지 자료를 열지 못했어요. 27~30번 비교 영상을 확인해 주세요.';
  }
  button.onclick=async()=>{
    if(!modal)bindUI();
    if(modal.open)return;
    if(by('play').textContent.trim()!=='재생')by('play').click();
    k=clamp(+by('time').value||0);
    by('detTime').value=k;
    by('detCamera').value=cam;
    modal.showModal();
    by('detWait').hidden=false;
    by('detWait').textContent='같은 시각의 원본을 여는 중…';
    try{
      await (loading??=load());
      if(!modal.open)return;
      seek(k);playback();
    }catch(e){loading=null;fail();}
  };
})();
