/* Paired causal replays. Only the local review controls know these bookmarks. */
const pathReview=(()=>{
  const by=id=>document.getElementById(id);
  const owns=choice=>choice==='kinematic';
  const examples=[
    ['start','처음부터',0],
    ['parking','오른쪽 주차열',72,54,-2.35,.32,17],
    ['passing','왼쪽 통행 차량',195,76,2.06,.34,18],
    ['handover','카메라 전환',229,196,1.57,.45,19],
    ['gap','16.40초',492,459,2.43,.35,18]
  ];
  let toolbar, details, frames, poses, zoom, focusId, frameKey;
  function prepare(db,clock,rig,hash,raw,target){
    const {fit,odometry,frames:before}=db;
    if(!db.telemetry_pose||db.origin!=='first-exposure'||db.stationary||
       [fit.frames,fit.corrections,odometry].some(arr=>arr.length!==clock.sourceSeq.length)||
       odometry.some(p=>p.length!==3||!p.every(Number.isFinite)))
      throw Error('자차 위치와 차량 자료의 시각이 달라요.');
    alignedReview.checkMotionPair(db,clock);
    const edited=fit.frames.map((group,k)=>{
      const delta=fit.corrections[k];
      if(before[k].length!==group.length)throw Error('비교 차량 수가 달라요.');
      return group.map((row,j)=>{
        const old=before[k][j];
        if(row.length!==old.length||row.some((v,i)=>(i<2||i===12||i>13)&&old[i]!==v))
          throw Error('차량 ID나 관측 근거가 달라요.');
        const patch=db.surfaces[k][j];
        if(!Object.hasOwn(delta,j))return patch;
        if(!patch||row[12]||'rgba' in delta[j]||'ref' in delta[j])
          throw Error('비교 차량의 사진이 달라요.');
        return {...patch,...delta[j]};
      });
    });
    const telemetry=stableVehicleUI.prepare(db,clock,rig,hash,raw);
    const kinematic=stableVehicleUI.prepare({...db,frames:fit.frames,surfaces:edited},clock,rig,hash,raw);
    poses=odometry;
    frames=[telemetry,kinematic];
    bind();
    Object.assign(target,{telemetry,kinematic});
  }

  function jump(sample){
    if(locked())return;
    stop();
    viewerHome();
    const [key,,tick,id,yaw,pitch,dist]=sample;
    by('vehicles').checked=true;
    by('fixedDiff').checked=false;
    by('motionMode').value='kinematic';
    by('motionPredict').checked=true;
    by('motionCompare').checked=true;
    by('stableLabels').checked=!!id;
    by('pathMagnify').checked=!!id;
    stableVehicleUI.focusNearest();
    if(id)stableVehicleUI.focus(id);
    if(!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value)){
      by('mode').value='rightRoad';
      by('mode').dispatchEvent(new Event('change',{bubbles:true}));
    }
    if(yaw!==undefined)orbitTo(yaw,pitch,dist);
    by('sourceCamera').value='chase';
    by('sourceCamera').dispatchEvent(new Event('change',{bubbles:true}));
    at(playbackTime(tick));
    if(key==='start')startPlayback();
  }

  function bind(){
    toolbar=document.createElement('div');
    toolbar.id='pathExamples';
    toolbar.setAttribute('role','group');
    toolbar.setAttribute('aria-label','차량 운동 상태 보정 전후 비교');
    toolbar.innerHTML='<strong>차량 전후</strong>';
    for(const item of examples){
      const button=document.createElement('button');
      button.id='path_'+item[0];
      button.type='button';
      button.textContent=item[1];
      button.title=item[2]?(item[2]/30).toFixed(2)+'초 · #'+item[3]:'보정 전후를 같은 시점에서 20초 동안 재생';
      button.onclick=()=>jump(item);
      toolbar.append(button);
    }
    const tools=document.createElement('label');
    tools.innerHTML='<input type="checkbox" id="pathMagnify">선택 차량 확대';
    const loop=document.createElement('button');
    loop.type='button';
    loop.id='pathSlow';
    loop.setAttribute('aria-pressed','false');
    loop.textContent='¼배속 반복';
    loop.onclick=()=>alignedReview.toggleLoop(true);
    toolbar.append(tools,loop);
    tools.querySelector('input').onchange=()=>{
      if(by('pathMagnify').checked){
        by('stableLabels').checked=true;
        if(!by('motionCompare').checked)by('motionCompare').click();
      }
      update();
    };
    const close=document.createElement('button');
    close.id='pathClose';
    close.type='button';
    close.textContent='보정 후만 보기';
    close.onclick=()=>{
      by('motionCompare').checked=false;
      by('motionCompare').dispatchEvent(new Event('change',{bubbles:true}));
    };
    toolbar.append(close);
    details=document.createElement('section');
    details.id='pathReading';
    details.hidden=true;
    details.setAttribute('aria-label','선택 차량의 최근 0.2초 비교');
    details.innerHTML='<strong id="pathID"></strong><div><span>도로 기준 이동</span><output id="pathStep"></output></div>'+
      '<div><span>좌우 흔들림</span><output id="pathBend"></output></div>'+
      '<small>직전 0.2초 · 이동은 정지 차에서, 좌우 흔들림은 직진 차에서 확인하세요.</small>';
    details.title='이동은 자차 운동을 뺀 양 끝 위치의 거리입니다. 좌우 흔들림은 두 위치의 중점에서 중간 시각의 차량이 옆으로 벗어난 거리입니다. 실제 위치 오차를 뜻하지 않습니다.';
    const host=by('vTransport')||by('time').parentElement;
    zoom=document.createElement('canvas');
    zoom.id='pathZoom';
    zoom.width=W*2;zoom.height=188;
    zoom.title='같은 화면 좌표를 같은 배율로 확대합니다. 오른쪽 눈금은 자차 운동을 뺀 직전 0.6초 궤적입니다. 한 칸은 2m이며, 위쪽이 자차 전방입니다.';
    zoom.hidden=true;
    host.after(toolbar,zoom,details);
  }
  function sync(kind,active,paired){
    if(!toolbar?.isConnected)return;
    toolbar.hidden=!active||!owns(kind);
    by('pathClose').hidden=toolbar.hidden||!paired;
    details.hidden=toolbar.hidden||!paired||!by('stableLabels').checked;
    if(!by('stableLabels').checked)by('pathMagnify').checked=false;
    by('pathSlow').hidden=toolbar.hidden||!paired;
    zoom.hidden=details.hidden||!by('pathMagnify').checked;
    if((toolbar.hidden||!paired)&&by('pathSlow').getAttribute('aria-pressed')==='true')stop();
  }
  function position(o,t){
    const [x,y,h]=poses[t], [a,b]=o.pose;
    const c=Math.cos(h),s=Math.sin(h);
    return [x+c*a+s*b,y-s*a+c*b];
  }
  function metrics(layer,k,focus){
    if(k<6||!focus)return null;
    const samples=[];
    for(let t=k-6;t<=k;t++){
      const o=layer[t].find(a=>a.id===focus.id&&a.segment===focus.segment);
      if(!o||o.predicted&&!by('motionPredict').checked)return null;
      samples.push(position(o,t));
    }
    const [x0,y0]=samples[0],[xm,ym]=samples[3],[x1,y1]=samples[6];
    const h=poses[k-3][2];
    const bend=Math.cos(h)*(xm-(x0+x1)/2)-Math.sin(h)*(ym-(y0+y1)/2);
    return [Math.hypot(x1-x0,y1-y0),Math.abs(bend)];
  }
  function describe(k,focus){
    if(!details||details.hidden)return;
    focusId=focus?.id;
    frameKey=k;
    by('pathID').textContent=focus?'#'+focus.id+' · '+(k/30).toFixed(2)+'초':'표시할 차량 없음';
    const values=frames.map(f=>metrics(f,k,focus));
    for(const [i,id] of ['pathStep','pathBend'].entries()){
      const out=by(id);
      if(values.some(v=>!v)){out.textContent='표시 이력 부족';continue;}
      const pair=values.map(v=>(v[i]*100).toFixed(1));
      out.innerHTML='<b>'+pair[0]+'</b> → <b>'+pair[1]+'</b> cm';
    }
  }
  function plot(ctx,k,layer,car,offset,color){
    // Past positions on fixed ground axes. A change of orbit never rotates the plot.
    const x=offset+W-87,y=104;
    const heading=poses[k][2],c=Math.cos(heading),s=Math.sin(heading);
    const [ax,ay]=position(car,k);
    ctx.save();
    ctx.translate(x,y);
    ctx.beginPath();ctx.rect(-81,-67,162,135);ctx.clip();
    ctx.strokeStyle='#284145';ctx.lineWidth=1;
    ctx.beginPath();
    for(let i=-4;i<=4;i++){
      const j=i*20+.5;
      ctx.moveTo(j,-68);ctx.lineTo(j,68);ctx.moveTo(-81,j);ctx.lineTo(81,j);
    }
    ctx.stroke();
    ctx.lineWidth=3;ctx.strokeStyle=color;ctx.fillStyle=color;
    ctx.beginPath();ctx.moveTo(0,0);
    for(let i=k-1;i>=Math.max(0,k-18);i--){
      const pt=layer[i].find(v=>v.id===car.id&&v.segment===car.segment);
      if(!pt||pt.predicted&&!by('motionPredict').checked)break;
      const [px,py]=position(pt,i),dx=px-ax,dy=py-ay;
      ctx.lineTo(10*(c*dx-s*dy),-10*(s*dx+c*dy));
    }
    ctx.stroke();
    ctx.beginPath();ctx.arc(0,0,4.2,0,Math.PI*2);ctx.fill();
    ctx.restore();
    ctx.fillStyle='#dceee9';ctx.font='15px "Malgun Gothic",sans-serif';
    ctx.fillText('0.6초 궤적 · 한 칸 2m',x-76,23);
  }
  function finish(c,index,k){
    if(!zoom||zoom.hidden||view.width!==W*2)return;
    const ctx=zoom.getContext('2d');
    ctx.fillStyle='#0c171e';ctx.fillRect(0,0,W*2,zoom.height);
    ctx.font='19px "Malgun Gothic",sans-serif';ctx.fillStyle='#cad7dc';
    const pair=frames.map(layer=>layer[k].find(o=>o.id===focusId));
    zoom.dataset.frame=k;
    zoom.dataset.focus=focusId??'';
    if(frameKey!==k||!pair[0]||!pair[1]){
      ctx.fillText('이 시각에는 선택한 차량이 없습니다. 차량을 다시 선택하거나 다른 시각으로 이동하세요.',24,98);
      return;
    }
    const loc=pair.map(o=>{
      const p=hasSourceCamera()?o.capturePose:o.pose;
      const q=world(p[0],p[1],o.body.size[2]*.47,index).map((a,i)=>a-c.eye[i]);
      const z=dot(q,c.f);
      return [W/2+F*dot(q,c.r)/z,H/2-F*dot(q,c.u)/z,z];
    });
    const [x,y,d]=loc[0].map((a,i)=>(a+loc[1][i])/2);
    const visible=loc.some(([u,v,z])=>z>.5&&u>=0&&u<W&&v>=0&&v<H);
    // Same crop centre and pixel scale on both halves. Never move an
    // individual image to make its tracked car line up with the other.
    const w=W-176,h=zoom.height;
    const scale=Math.min(5,Math.max(1,74*d/(F*pair[0].body.size[2])));
    const sw=w/scale,sh=h/scale;
    const sx=Math.max(0,Math.min(W-sw,x-sw/2)),sy=Math.max(0,Math.min(H-sh,y-sh*.53));
    for(let side=0;side<2;side++){
      const off=side*W,car=pair[side],color=side?'#89e5cf':'#ffd392';
      if(visible){
        for(const src of [view,ego])ctx.drawImage(src,off+sx,sy,sw,sh,off,0,w,h);
      }else{
        ctx.fillStyle='#bdc9cf';ctx.font='18px "Malgun Gothic",sans-serif';
        ctx.fillText('선택한 차량이 화면 밖에 있습니다.',off+18,100);
      }
      const label=(side?'보정 후':'보정 전')+'   #'+focusId+'   '+(car.predicted?'예측':'관측')+(visible?'   ×'+scale.toFixed(1):'');
      ctx.font='bold 16px "Malgun Gothic",sans-serif';
      ctx.fillStyle='#081419eb';ctx.fillRect(off,0,ctx.measureText(label).width+24,31);
      ctx.fillStyle=color;ctx.fillText(label,off+10,22);
      plot(ctx,k,frames[side],car,off,color);
    }
    if(!visible)return;
    overlay.save();overlay.lineWidth=1.8;
    for(const off of [0,W]){
      overlay.strokeStyle=off?'#89e5cf':'#ffd392';
      overlay.beginPath();
      const r=Math.max(14,.9*F*pair[0].body.size[2]/Math.max(1,d));
      for(const sign of [-1,1]){
        const px=off+x+sign*r;
        overlay.moveTo(px-4*sign,y-8);overlay.lineTo(px,y-8);
        overlay.lineTo(px,y+8);overlay.lineTo(px-4*sign,y+8);
      }
      overlay.stroke();
    }
    overlay.restore();
  }
  function magnified(){return !!zoom&&!zoom.hidden;}
  return {prepare,sync,owns,describe,finish,magnified};
})();
