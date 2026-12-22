/* Joint camera association is exported separately. The older vehicle number
   is an exposure-local link, not necessarily the current persistent identity. */
const multiMatch=(()=>{
  const by=id=>document.getElementById(id);
  const key=r=>r[0]+'/'+r[1];
  const objectKey=o=>o.id+'/'+o.segment;
  const maps=[], cases=[];
  let highlight;
  const sensor={front:'전방',left_pillar:'왼쪽 필러',right_pillar:'오른쪽 필러',
    left_repeater:'왼쪽 리피터',right_repeater:'오른쪽 리피터',back:'후방'};
  const stateText={moving:'이동',stopped:'정지',unknown:'판단 보류'};

  // Match hw4_vehicle_appearance.surface_projection. Move the eye and
  // the camera-to-body axes into the updated box frame at exposure time.
  // The texture bytes and observed image rectangle never move between cars.
  function reproject(photo,from,to,size){
    if(!photo)return null;
    const angle=to[7]-from[7],c=Math.cos(angle),s=Math.sin(angle);
    const dx=from[5]-to[5],dy=from[6]-to[6],u=Math.cos(to[7]),v=Math.sin(to[7]);
    const [ex,ey,ez]=photo.eye;
    const eye=[c*ex-s*ey+u*dx-v*dy,s*ex+c*ey+v*dx+u*dy,ez];
    const axes=photo.axes.slice();
    for(let i=0;i<3;i++){
      axes[i]=c*photo.axes[i]-s*photo.axes[i+3];
      axes[i+3]=s*photo.axes[i]+c*photo.axes[i+3];
    }
    const [f,k]=photo.lens,[l,t,w,h]=photo.rect;
    const lo=[Infinity,Infinity],hi=[-Infinity,-Infinity];
    for(let corner=0;corner<8;corner++){
      const x=((corner&1) ? .5 : -.5)*size[0]-eye[0];
      const y=((corner&2) ? .5 : -.5)*size[1]-eye[1];
      const z=(corner&4?size[2]:0)-eye[2];
      const at=i=>x*axes[i]+y*axes[i+3]+z*axes[i+6];
      const ax=at(0),ay=at(1),d=at(2);
      if(d<.15)return null;
      const radial=2*f/Math.max(.01,d+Math.sqrt(Math.max(.0001,d*d+4*k*(ax*ax+ay*ay))));
      const uv=[319.5+ax*radial,207.5+ay*radial];
      for(let i=0;i<2;i++){
        lo[i]=Math.min(lo[i],uv[i]);hi[i]=Math.max(hi[i],uv[i]);
      }
    }
    // Do not stretch an unrelated patch onto a non-overlapping projection.
    if(hi[0]<=l||hi[1]<=t||lo[0]>=l+w||lo[1]>=t+h)return null;
    const affine=[1,1,0,0];
    for(let i=0;i<2;i++){
      const origin=i?t:l,end=origin+(i?h:w);
      if(origin<2||end>=(i?414:638))continue;
      affine[i]=Math.max(.82,Math.min(1.22,(end-origin)/Math.max(1,hi[i]-lo[i])));
      affine[2+i]=(origin+end-affine[i]*(lo[i]+hi[i]))/2;
    }
    if(![...eye,...axes,...affine].every(Number.isFinite))return null;
    return {...photo,eye,axes,affine};
  }

  function prepare(run,db,edited,clock,rig,hash,raw,baseline){
    const n=db.seq.length, anchors=new Map();
    if(run.rig!==rig||!run.bodies||[run.seq,run.frames,run.links].some(f=>f?.length!==n)||
       run.seq.some((v,i)=>v!==db.seq[i]))throw Error('6카메라 매칭 시각이나 캘리가 달라요.');
    const surfaces=run.frames.map((rows,k)=>{
      if(run.links[k]?.length!==rows.length)throw Error('6카메라 연결 자료의 길이가 달라요.');
      const direct=new Map(db.fit.frames[k].map((r,i)=>[key(r),i]));
      return rows.map((row,j)=>{
        const id=key(row),link=run.links[k][j];
        if(row[12]){
          if(anchors.get(id)!==row[15]||row[15]>=run.seq[k])throw Error('매칭 차량의 이전 원본 시각이 달라요.');
          return null;
        }
        if(row[15]!==run.seq[k])throw Error('매칭 차량의 관측 시각이 달라요.');
        anchors.set(id,row[15]);
        if(!link)return null;
        const i=direct.get(key(link)), src=db.fit.frames[k][i];
        if(!src||src[12])return null;
        const photo=edited[k][i],size=run.bodies[id].size;
        if(!photo)return null;
        if(src.slice(5,8).every((x,q)=>x===row[q+5])&&
           db.bodies[key(link)].size.every((x,q)=>x===size[q]))return photo;
        return reproject(photo,src,row,size);
      });
    });
    const result=stableVehicleUI.prepare({...db,bodies:run.bodies,frames:run.frames,surfaces},clock,rig,hash,raw);
    if(baseline)buildLinks(result,baseline,run.links,run.assigned);
    return result;
  }

  function buildLinks(result,baseline,links,assigned){
    const previous=new Map(),best=new Map(),history=new Map();
    maps.length=cases.length=0;
    for(const [k,group] of result.entries()){
      const prior=new Map(baseline[k].map(o=>[objectKey(o),o]));
      const before=new Map(),after=new Map(),sources=new Map();
      // Direct links take precedence. A coast may follow only its last
      // observed source if that source is still present and not reassigned.
      for(const coast of [false,true])for(const [j,car] of group.entries()){
        if(car.predicted!==coast)continue;
        const link=links[k][j],id=objectKey(car),last=previous.get(id);
        // A rejected detection can still have an assigned camera. Count only
        // accepted observations. History is per ID/segment and never looks ahead.
        const priorSource=history.get(id);
        const names=!coast&&assigned?.[k]?.[j]?
          [...new Set(assigned[k][j].map(a=>sensor[a[0]]).filter(Boolean))].sort().join(' + '):'';
        let sample;
        if(coast){
          if(priorSource?.last===car.last)sample={...priorSource,held:priorSource.held+1};
        }else if(names){
          const change=priorSource&&priorSource.names!==names;
          sample={names,last:car.last,tick:k,held:0,transition:change?
            {from:priorSource.names,end:priorSource.tick,start:k,gap:priorSource.held}:priorSource?.transition};
        }
        if(sample){history.set(id,sample);sources.set(car.id,sample);}
        else history.delete(id);
        const oldKey=link?key(link):(coast?last?.key:null);
        const old=prior.get(oldKey);
        if(!old||after.has(oldKey))continue;
        after.set(oldKey,car);before.set(car.id,old);
        if(coast)continue;
        if(last&&last.key!==oldKey){
          cases.push({k,id:car.id,from:last.id,to:old.id,car,old,change:true});
        }
        previous.set(id,{key:oldKey,id:old.id});
        const shift=Math.hypot(car.pose[0]-old.pose[0],car.pose[1]-old.pose[1]);
        const [x,y]=car.pose;
        if(y>0&&Math.abs(x)<.7*(y+8)&&(!best.has(id)||best.get(id).shift<shift))
          best.set(id,{k,id:car.id,to:old.id,car,old,change:false,shift});
      }
      maps.push({before,after,sources});
    }
    // Display-only bookmarks. No selection here modifies either track.
    if(!cases.length)cases.push(...[...best.values()].sort((a,b)=>b.shift-a.shift).slice(0,12).sort((a,b)=>a.k-b.k));
    const score=e=>{
      const [x,y]=e.car.pose;
      return (y<=0||Math.abs(x)>.7*(y+8)?1000:0)+Math.hypot(x,y);
    };
    highlight=cases.length?cases.reduce((a,b)=>score(a)<=score(b)?a:b):null;
  }
  const original=(k,id)=>maps[k]?.before.get(id);
  const mapped=(k,car)=>maps[k]?.after.get(objectKey(car));
  function evidence(k,car,history=false){
    if(!car)return '';
    const source=maps[k]?.sources.get(car.id);
    if(!source)return car.predicted?'예측':'관측';
    const time=i=>(i/30).toFixed(2)+'초';
    if(car.predicted)return '예측 · 마지막 관측 '+source.names+' '+time(source.tick);
    const t=source.transition;
    if(history&&t)return t.from+' '+time(t.end)+' → '+
      (t.gap?'예측 '+t.gap+'프레임 → ':'')+source.names+' '+time(t.start)+'부터';
    return source.names+' 관측';
  }
  const caption=e=>(e.k/30).toFixed(2)+'초 · '+(e.change?
    '이전 #'+e.from+' → #'+e.to:'이전 #'+e.to)+' / 현재 #'+e.id;

  function bind(toolbar,details,jump){
    const entry=document.createElement('button');
    entry.id='path_multi';entry.type='button';entry.textContent='6카메라 매칭 전후';
    entry.title='같은 시각에 다른 차량 번호로 이어졌던 관측을 비교합니다.';
    // Keep the user's physical camera across bookmarks and replay. Only
    // orbit the chase view when a selected example would be out of frame.
    const open=(e,view=by('sourceCamera').value)=>{
      let yaw;
      if(e&&view==='chase'){
        const [x,y]=e.car.pose;
        if(y<0||Math.abs(x+.42)>.72*(y+15))yaw=Math.atan2(-x-.42,-y);
      }
      jump(e?['multi','',e.k,e.id,yaw]:['start','',0],'multi',view);
    };
    const query=new URLSearchParams(location.search);
    let first=query.get('review')==='multi';
    entry.onclick=()=>{
      const sample=first&&cases.find(e=>String(e.id)===query.get('match'));
      const requested=first&&query.get('cameraView');
      first=false;
      open(sample||highlight,Object.hasOwn(sensor,requested)?requested:undefined);
    };
    by('vOpen').prepend(entry);
    const tools=document.createElement('span');
    tools.id='multiTools';tools.hidden=true;
    tools.innerHTML='<strong>6카메라 매칭</strong><button type="button" id="multi_start">20초 전체 재생</button>'+
      '<button type="button" id="multi_focus">선택 구간</button>'+
      '<select id="multi_cases" aria-label="이전 차량 번호와 현재 연결 번호 비교"></select>';
    toolbar.prepend(tools);
    tools.querySelector('#multi_start').onclick=()=>open(null);
    const focus=tools.querySelector('#multi_focus');
    focus.hidden=!highlight;
    if(highlight){
      focus.textContent=(highlight.k/30).toFixed(2)+'초 · #'+highlight.id;
      focus.title=caption(highlight);
      focus.onclick=()=>open(highlight);
    }
    const menu=tools.querySelector('#multi_cases');
    menu.add(new Option((cases[0]?.change?'이전 ID가 바뀐 구간':'위치 차이 예시')+' · '+cases.length+'건',''));
    menu.disabled=!cases.length;
    cases.forEach((e,i)=>menu.add(new Option(caption(e),String(i))));
    menu.onchange=()=>{if(menu.value!=='')open(cases[Number(menu.value)]);};
    const reading=document.createElement('div');
    reading.id='multiReading';reading.hidden=true;
    reading.innerHTML='<output id="multiLink"></output><span id="multiShift"></span>';
    const observation=document.createElement('span');
    observation.id='multiSources';reading.append(observation);
    details.append(reading);
  }

  function describe(k,id,current){
    const paired=by('motionCompare').checked,old=paired?original(k,id):null;
    const status=o=>!o?'연결 없음':'#'+o.id+' '+(o.predicted?
      (by('motionPredict').checked?'예측':'예측 숨김'):'관측')+' · '+stateText[o.status];
    const menu=by('multi_cases');
    menu.value=String(cases.findIndex(e=>e.k===k&&e.id===id));
    if(menu.selectedIndex<0)menu.value='';
    by('pathID').textContent=(k/30).toFixed(2)+'초';
    const selected=current?status(current):id===undefined?'선택 없음':'#'+id+' 표시 없음';
    by('multiLink').innerHTML=(paired?'<b>이전 '+status(old)+'</b> · ':'')+
      '<b class="currentTrack">현재 '+selected+'</b>';
    const shift=by('multiShift');
    const description=evidence(k,current,true);
    by('multiSources').textContent=current?.predicted?description.replace(/^예측 · /,''):description;
    shift.hidden=!paired;
    if(!paired){shift.textContent='';return;}
    if(!old||!current||(!by('motionPredict').checked&&old.predicted)){
      shift.textContent='같은 시점의 두 위치가 필요해요.';
      return;
    }
    const p=hasSourceCamera()?'capturePose':'pose',a=old[p],b=current[p];
    shift.textContent='차체 중심 차이 '+Math.hypot(a[0]-b[0],a[1]-b[1]).toFixed(2)+' m';
  }
  return {prepare,original,mapped,bind,describe,evidence,stateText};
})();

/* Paired causal replays. Only the local review controls know these bookmarks. */
const pathReview=(()=>{
  const by=id=>document.getElementById(id);
  const owns=choice=>choice==='crossing'||choice==='imm'||choice==='world'||choice==='kinematic'||choice==='gap'||choice==='multi';
  const modes=choice=>choice==='crossing'?['imm','crossing']:choice==='imm'?['world','imm']:choice==='world'?['multi','world']:choice==='multi'?['gap','multi']:choice==='gap'?['kinematic','gap']:['telemetry','kinematic'];
  const examples=[
    ['start','처음부터',0],
    ['parking','오른쪽 주차열',72,54,-2.35,.32,17],
    ['passing','왼쪽 통행 차량',195,76,2.06,.34,18],
    ['handover','카메라 전환',229,196,1.57,.45,19],
    ['gap','16.40초',492,459,2.43,.35,18]
  ];
  let toolbar, details, frames, poses, zoom, focusId, frameKey, layers, isGap, isMulti, isWorld, isImm, isCrossing;
  let baselineReasons, gapCases;
  const gapFocus=['review','5.80초 · 왼쪽',174,76];
  const reasonText={occupied:'차체 겹침',conflict:'검출 충돌',uncertain:'위치 불확실',
                    existence:'존재 근거 부족',unconfirmed:'관측 부족'};
  const idKey=row=>row[0]+'/'+row[1];

  // The gap experiment can add or suppress predicted rows. Source photos
  // belong to measured identities, never to the array index after filtering.
  function prepareGap(run,db,edited,clock,rig,hash,raw){
    const n=db.seq.length;
    if(run.rig!==rig||run.seq?.length!==n||run.frames?.length!==n||
       run.seq.some((s,k)=>s!==db.seq[k]))throw Error('깜빡임 비교 시각이나 캘리가 달라요.');
    const last=new Map();
    const surfaces=run.frames.map((rows,k)=>{
      const observed=new Map();
      db.fit.frames[k].forEach((r,j)=>{if(!r[12])observed.set(idKey(r),j);});
      const patches=rows.map(row=>{
        const key=idKey(row);
        if(row[12]){
          if(row[15]!==last.get(key)||row[15]>=run.seq[k])throw Error('차량 예측의 최근 관측이 달라요.');
          return null;
        }
        const j=observed.get(key);
        const base=db.fit.frames[k][j];
        if(!base||base.length!==row.length||base.some((v,i)=>v!==row[i]))
          throw Error('깜빡임 비교의 직접 관측이 달라요.');
        observed.delete(key);
        last.set(key,row[15]);
        return edited[k][j];
      });
      if(observed.size)throw Error('깜빡임 비교의 직접 관측이 빠졌어요.');
      return patches;
    });
    return stableVehicleUI.prepare({...db,frames:run.frames,surfaces},clock,rig,hash,raw);
  }

  // Review links only. These use the difference at the selected time,
  // independent of which IDs appear later in either recording.
  function differences(before,after){
    const cases=[];
    let prior=new Set();
    for(let k=0;k<before.length;k++){
      const changes=new Set();
      for(const [source,other,added] of [[after,before,true],[before,after,false]]){
        const present=new Set(other[k].map(idKey));
        for(const r of source[k]){
          const key=idKey(r);
          if(present.has(key))continue;
          changes.add(key);
          if(prior.has(key))continue;
          const reason=baselineReasons[k].get(key);
          const label=added?(reasonText[reason]||'예측 연결'):'예측 제외';
          cases.push(['change',(k/30).toFixed(2)+'초 · #'+r[0]+' · '+label,k,r[0]]);
        }
      }
      prior=changes;
    }
    return cases;
  }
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
    Object.assign(target,{telemetry,kinematic});
    if(window.hw4GapReview){
      try{
        const gap=prepareGap(window.hw4GapReview,db,edited,clock,rig,hash,raw);
        baselineReasons=db.hold.decisions.map(group=>new Map(group.map(r=>[idKey(r),r[7]])));
        gapCases=differences(fit.frames,window.hw4GapReview.frames);
        target.gap=gap;
      }catch(error){
        console.error('깜빡임 비교 자료를 확인하세요.',error);
        by('motionBox').insertAdjacentText('afterbegin','차량 표시 자료 불일치 · 기존 운동 상태 보정으로 열었어요.');
      }
    }
    if(target.gap&&window.hw4MultiReview){
      try{
        const run=window.hw4MultiReview;
        if(run.beforeWorld){
          // Share the ID, size, appearance source and exposure for both panels.
          // Keep the original gap → joint match comparison available separately.
          if(run.beforeWorld.length!==run.frames.length||run.frames.some((f,k)=>
            f.length!==run.beforeWorld[k].length||f.some((r,i)=>{
              const old=run.beforeWorld[k][i];
              return old.length!==r.length||r.some((x,j)=>(j<2||j>=12)&&old[j]!==x);
            })))throw Error('정지·이동 비교 차량이나 관측이 일치하지 않아요.');
          target.multi=multiMatch.prepare({...run,frames:run.beforeWorld},db,edited,clock,rig,hash,raw,target.gap);
          if(run.beforeIMM || run.imm){
            if(run.beforeIMM?.length!==run.frames.length||run.imm?.length!==run.frames.length||
               run.frames.some((f,k)=>f.length!==run.beforeIMM[k].length||f.length!==run.imm[k].length||
                 f.some((r,i)=>{
                   const old=run.beforeIMM[k][i],m=run.imm[k][i];
                   return old.length!==r.length||r.some((x,j)=>(j<2||j>=12)&&old[j]!==x)||
                     m?.length!==8||!m.every(Number.isFinite)||m.slice(0,4).some(v=>v<0)||
                     Math.abs(m[0]+m[1]+m[2]-1)>.00002||!!m[5]!== (r[13]==='stopped');
                 })))throw Error('두 추정기의 차량이나 모델 확률이 일치하지 않아요.');
            const previous=multiMatch.prepare({...run,frames:run.beforeIMM},db,edited,clock,rig,hash,raw);
            const updated=multiMatch.prepare(run,db,edited,clock,rig,hash,raw);
            for(const [k,rows] of updated.entries()){
              for(const [i,car] of rows.entries()){
                if(car.id!==run.frames[k][i][0]||car.segment!==run.frames[k][i][1])
                  throw Error('차량 추적 번호가 달라요.');
                car.imm=run.imm[k][i];
              }
            }
            target.world=previous;
            target.imm=updated;
            if(run.beforeHeading){
              // Compare poses only. Keep track identity, model weights and observation flags identical.
              if(run.beforeHeading.length!==run.frames.length||
                 run.frames.some((f,k)=>f.length!==run.beforeHeading[k]?.length||
                   f.some((r,i)=>{
                     const base=run.beforeHeading[k][i];
                     return base?.length!==r.length||r.some((x,j)=>(j<2||j>=12)&&base[j]!==x);
                   })))throw Error('방향 비교에 사용된 차량 ID나 관측이 달라요.');
              const base=multiMatch.prepare({...run,frames:run.beforeHeading},db,edited,clock,rig,hash,raw);
              base.forEach((rows,k)=>rows.forEach((car,i)=>{car.imm=run.imm[k][i]}));
              target.imm=base;
              target.crossing=updated;
              if(run.identity){
                target.identity=multiMatch.prepare(run.identity,db,edited,clock,rig,hash,raw);
              }
            }
          }else{
            target.world=multiMatch.prepare(run,db,edited,clock,rig,hash,raw);
          }
        }else{
          target.multi=multiMatch.prepare(run,db,edited,clock,rig,hash,raw,target.gap);
        }
      }catch(error){
        console.error('6카메라 매칭 자료를 확인하세요.',error);
        by('motionBox').insertAdjacentText('afterbegin','6카메라 매칭 자료 불일치 · 기존 차량 표시로 열었어요.');
      }
    }
    poses=odometry;layers=target;
    frames=[telemetry,kinematic];
    bind();
  }

  function jump(sample,kind='kinematic',viewName='chase'){
    if(locked())return;
    stop();
    viewerHome();
    const [key,,tick,id,yaw,pitch,dist]=sample;
    by('vehicles').checked=true;
    by('fixedDiff').checked=false;
    by('motionMode').value=kind;
    by('motionPredict').checked=true;
    by('motionCompare').checked=true;
    by('stableLabels').checked=id!==undefined;
    by('pathMagnify').checked=id!==undefined;
    stableVehicleUI.focusNearest();
    if(id!==undefined)stableVehicleUI.focus(id);
    if(!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value)){
      by('mode').value='rightRoad';
      by('mode').dispatchEvent(new Event('change',{bubbles:true}));
    }
    if(yaw!==undefined)orbitTo(yaw,pitch,dist);
    by('sourceCamera').value=viewName;
    by('sourceCamera').dispatchEvent(new Event('change',{bubbles:true}));
    if(kind==='gap'){
      const chosen=gapCases.findIndex(e=>e[2]===tick&&e[3]===id);
      by('gap_cases').value=chosen<0?'':String(chosen);
    }
    at(playbackTime(tick));
    if(key==='start')startPlayback();
  }

  // Test the selected panel's camera ray against the rendered vehicles.
  // Do this only on a tap. Rendering and dragging do no per-vehicle hit work.
  let lastPair=null;
  function pickCar(event){
    const single=isMulti&&!by('motionCompare').checked&&view.width===W;
    if(!lastPair||locked()||toolbar.hidden||!single&&(!by('motionCompare').checked||view.width!==2*W))return;
    const {c,index,k}=lastPair, rect=view.getBoundingClientRect();
    const x=(event.clientX-rect.left)*view.width/rect.width;
    const y=(event.clientY-rect.top)*H/rect.height;
    if(x<0||y<0||x>=view.width||y>=H)return;
    const side=Number(single||x>=W);
    const ray=c.f.map((f,i)=>f+((x%W-W/2)*c.r[i]+(H/2-y)*c.u[i])/F);
    const sceneYaw=poseAt(index)[2], source=hasSourceCamera();
    let best=Infinity, hit=null;
    for(const car of frames[side][k]){
      if(car.predicted&&!by('motionPredict').checked)continue;
      const p=source?car.capturePose:car.pose, size=car.body.size;
      const centre=world(p[0],p[1],size[2]/2,index);
      const delta=centre.map((a,i)=>a-c.eye[i]);
      const yaw=p[2]+sceneYaw, cs=Math.cos(yaw), sn=Math.sin(yaw);
      const axes=[[cs,-sn,0],[sn,cs,0],[0,0,1]];
      let near=.5, far=Infinity;
      for(let i=0;i<3;i++){
        const d=dot(delta,axes[i]), v=dot(ray,axes[i]), h=size[i]/2;
        if(Math.abs(v)<1e-8){
          if(Math.abs(d)>h){far=-1;break;}
          continue;
        }
        const a=(d-h)/v,b=(d+h)/v;
        near=Math.max(near,Math.min(a,b));
        far=Math.min(far,Math.max(a,b));
        if(near>far)break;
      }
      if(near<=far&&near<best){best=near;hit=car;}
    }
    if(!hit)return;
    if(isMulti&&!isWorld&&!side){
      hit=multiMatch.mapped(k,hit);
      if(!hit)return;
    }
    stop();
    stableVehicleUI.focus(hit.id);
    by('stableLabels').checked=true;
    by('pathMagnify').checked=!single;
    at(playbackTime(k));
  }
  function bindPicking(){
    let down=null;
    view.addEventListener('pointerdown',e=>{
      down=e.isPrimary&&e.button===0&&!e.shiftKey&&lastPair?
        {id:e.pointerId,x:e.clientX,y:e.clientY}:null;
    });
    const moved=e=>!down||e.pointerId!==down.id||Math.hypot(e.clientX-down.x,e.clientY-down.y)>4;
    view.addEventListener('pointermove',e=>{if(moved(e))down=null;});
    view.addEventListener('pointercancel',()=>{down=null;});
    view.addEventListener('pointerup',e=>{
      const tap=!moved(e);down=null;
      if(tap)pickCar(e);
    });
  }

  function bindGaps(){
    const entry=document.createElement('button');
    entry.id='path_gaps';entry.type='button';
    entry.textContent='깜빡임 전후';
    entry.title='5.80초의 왼쪽 차량과 전체 20초의 표시 차이를 같은 시점에서 비교';
    entry.onclick=()=>jump(gapFocus,'gap');
    by('vOpen').prepend(entry);
    const controls=document.createElement('span');
    controls.id='gapTools';
    controls.innerHTML='<strong>깜빡임 전후</strong>'+
      '<button type="button" id="gap_start">20초 전체 재생</button>'+
      '<button type="button" id="gap_focus">5.80초 · 왼쪽</button>'+
      '<select id="gap_cases" aria-label="차량 표시 차이가 시작되는 시각"></select>';
    toolbar.append(controls);
    controls.querySelector('#gap_start').onclick=()=>jump(examples[0],'gap');
    controls.querySelector('#gap_focus').onclick=()=>jump(gapFocus,'gap');
    const menu=controls.querySelector('#gap_cases');
    // Bookmarks never alter the trajectory or invent a comparison.
    for(const [name,label,tick,id] of [['overlap','6.20초 · 차체 겹침',186,107],['conflict','9.47초 · 검출 충돌',284,242]]){
      const sample=gapCases.find(s=>s[2]===tick&&s[3]===id);
      if(!sample)continue;
      const btn=document.createElement('button');
      btn.id='gap_'+name;
      btn.type='button';
      btn.textContent=label;
      btn.title=sample[1];
      btn.onclick=()=>jump(sample,'gap');
      menu.before(btn);
    }
    menu.title='6개 카메라 전체 기준입니다. 후방 상공뷰 밖에 있는 차량도 포함합니다.';
    menu.add(new Option('표시가 달라진 구간 · '+gapCases.length+'건',''));
    gapCases.forEach((s,i)=>menu.add(new Option(s[1],String(i))));
    menu.disabled=gapCases.length===0;
    menu.onchange=()=>{if(menu.value!=='')jump(gapCases[Number(menu.value)],'gap');};
  }
  // These are review bookmarks only. They never feed back into the filter.
  const worldExamples=[
    ['pillar','필러 정지차',115,65],
    ['stopped','카메라 겹침',280,188],
    ['moving','왼쪽 이동차',221,92],
    ['residual','미관측 구간',341,321],
    ['axis','측면 차량 방향',117,72],
    ['nearAxis','오른쪽 차량',67,12]
  ];

  function worldSummary(){
    // Evaluation is deliberately separate from playback and from pose updates.
    const panel=document.createElement('details');
    panel.id='worldStats';
    panel.hidden=true;
    panel.innerHTML='<summary>20초 전체 지표 보기</summary>';
    panel.refresh=()=>{
      if(!panel.open)return;
      const source=isCrossing?'crossing':isImm?'imm':'world';
      if(panel.dataset.source===source)return;
      panel.dataset.source=source;
      panel.querySelectorAll('table,p').forEach(n=>n.remove());
      const score=layer=>{
        const tracks=new Map(),still=[],lateral=[],moving=[],along=[],all=[];
        for(const [k,rows] of layer.entries()){
          for(const car of rows){
            const key=car.id+'/'+car.segment;
            let history=tracks.get(key);
            if(history?.at(-1)?.k!==k-1||!history)history=[];
            history.push({k,p:position(car,k),state:car.status});
            if(history.length>16)history.shift();
            tracks.set(key,history);
            if(history.length===16&&history.every(a=>a.state==='stopped')){
              const [x,y]=history[0].p,[u,v]=history[15].p;
              still.push(Math.hypot(u-x,v-y)*100);
            }
            if(history.length<7)continue;
            const win=history.slice(-7);
            const [x,y]=win[0].p,[u,v]=win[6].p,[a,b]=win[3].p;
            const dx=100*(a-(x+u)/2),dy=100*(b-(y+v)/2);
            const h=poses[k-3][2],c=Math.cos(h),s=Math.sin(h);
            const cross=Math.abs(c*dx-s*dy);
            all.push(cross);
            if(win.every(p=>p.state==='stopped'))lateral.push(cross);
            if(win.every(p=>p.state==='moving')){
              moving.push(cross);
              along.push(Math.abs(s*dx+c*dy));
            }
          }
        }
        return {still,lateral,moving,along,all};
      };
      const [a,b]=modes(source).map(key=>score(layers[key]));
      const quantile=(arr,p=.95)=>{
        if(!arr.length)return '—';
        const x=arr.slice().sort((m,n)=>m-n),i=(x.length-1)*p,j=Math.floor(i);
        return (x[j]+(i-j)*(x[Math.ceil(i)]-x[j])).toFixed(2)+' cm';
      };
      const counts=arr=>arr.filter(x=>x>10).length+'회';
      let html='<table><thead><tr><th>차량과 지표</th><th>보정 전</th><th>보정 후</th><th>측정 구간</th></tr></thead><tbody>';
      for(const [title,key,format] of [
        ['정지 · 0.5초 이동 중앙값','still',arr=>quantile(arr,.5)],
        ['정지 · 좌우 흔들림 P95','lateral',quantile],
        ['이동 · 좌우 흔들림 P95','moving',quantile],
        ['이동 · 앞뒤 흔들림 P95','along',quantile],
        ['이동 · 좌우 10cm 초과','moving',counts],
        ['전체 · 좌우 흔들림 P95','all',quantile],
        ['전체 · 좌우 10cm 초과','all',counts]
      ]){
        html+='<tr><th scope="row">'+title+'</th><td>'+format(a[key])+'</td><td>'+format(b[key])+
          '</td><td>'+a[key].length.toLocaleString('ko-KR')+'</td></tr>';
      }
      panel.insertAdjacentHTML('beforeend',html+'</tbody></table>'+
        '<p>예측을 포함한 전체 기록에서 같은 ID의 연속 구간을 한 프레임씩 옮겨 측정했어요. 같은 사건이 여러 번 집계될 수 있어요.</p>'+
        '<p>흔들림은 0.2초 간격의 두 위치를 직선으로 이었을 때 중간 시점이 벗어난 거리예요. P95는 측정값의 95%가 이 값 이하라는 뜻이에요. 실제 회전과 가속의 영향도 포함돼요.</p>');
    };
    panel.addEventListener('toggle',panel.refresh);
    return panel;
  }

  function bindWorld(){
    const entry=document.createElement('button');
    entry.id='path_world';
    entry.type='button';
    entry.textContent='정지·이동 보정 전후';
    entry.title='같은 차의 6카메라 매칭 위치와 월드 좌표 보정 결과를 나란히 봅니다.';
    let latest;
    if(layers.imm){
      latest=document.createElement('button');
      latest.id='path_imm';
      latest.type='button';
      latest.textContent='차량 추적 전후';
      latest.title='직전 월드 좌표 추정과 재투영·IMM 적용 결과를 같은 시각에 비교합니다.';
      if(layers.crossing){
        latest.textContent='이전 IMM 전후';
        by('vInspect').append(latest);
        const direction=document.createElement('button');
        direction.id='path_crossing';
        direction.type='button';
        direction.textContent='차량 방향 전후';
        direction.title='기존 IMM과 방향·위치 연속 보정을 같은 차에서 비교합니다.';
        direction.onclick=()=>choose('crossing');
        if(layers.identity){
          by('vInspect').append(direction);
          const identity=document.createElement('button');
          identity.type='button';
          identity.id='path_identity';
          identity.textContent='차량 ID·이동 전후';
          identity.title='현재 시각의 기존 방향 보정과 가림 대응 결과를 나란히 봅니다.';
          identity.onclick=()=>{
            if(locked())return;
            const wasPaired=by('motionCompare').checked&&by('motionMode').value==='identity';
            if(wasPaired){
              by('motionCompare').checked=false;
              by('motionCompare').dispatchEvent(new Event('change',{bubbles:true}));
            }else{
              jump(['identity','',playbackIndex(frame)],'identity',by('sourceCamera').value);
            }
          };
          by('vOpen').prepend(identity);
        }else by('vOpen').prepend(direction);
      }else by('vOpen').prepend(latest);
      entry.textContent='이전 정지·이동 보정 전후';
      by('vInspect').append(entry);
    }else by('vOpen').prepend(entry);
    const tools=document.createElement('span');
    tools.id='worldTools';
    tools.hidden=true;
    toolbar.prepend(tools);
    const open=(example,view=by('sourceCamera').value,mode=isCrossing?'crossing':isImm?'imm':'world')=>{
      if(!example){
        jump(['start','',0],mode,view);
        return;
      }
      const [key,title,k,id]=example;
      const car=layers[mode][k]?.find(o=>o.id===id);
      if(!car)return;
      const [x,y]=car.pose;
      const yaw=view==='chase'?Math.atan2(-x-.42,-y):undefined;
      jump([key,title,k,id,yaw,.37,17],mode,view);
    };
    const add=(id,label,action)=>{
      const b=document.createElement('button');
      b.id='world_'+id;b.type='button';b.textContent=label;
      b.onclick=action;
      tools.append(b);
      return b;
    };
    add('start','20초 전체 재생',()=>open(null));
    const available=worldExamples.filter(([,,k,id])=>layers.world[k]?.some(o=>o.id===id));
    for(const e of available){
      const [key,title,k,id]=e;
      const button=add(key,title,()=>open(e));
      button.title=(k/30).toFixed(2)+'초 · #'+id;
    }
    const query=new URLSearchParams(location.search);
    let link=query.get('review');
    const choose=mode=>{
      const name=link===mode?query.get('sample'):null;
      const requested=link===mode?query.get('cameraView'):null;
      link=null;
      const view=Array.from(by('sourceCamera').options).some(o=>o.value===requested)?requested:undefined;
      const sample=name||(mode==='crossing'?'axis':mode==='imm'?'pillar':'stopped');
      open(sample==='all'?null:available.find(e=>e[0]===sample)||available[0],view,mode);
    };
    entry.onclick=()=>choose('world');
    if(latest)latest.onclick=()=>choose('imm');
    const info=document.createElement('div');
    info.id='worldReading';info.hidden=true;
    info.innerHTML='<span id="worldSource"></span><output id="worldMetric"></output><span id="worldModes"></span>';
    details.append(info);
  }

  function describeWorld(k,car,id){
    const field=by('worldMetric');
    const state=car?multiMatch.stateText[car.status]:'표시 없음';
    by('pathID').textContent=(id===undefined?'선택 없음':'#'+id)+' · '+state+' · '+(k/30).toFixed(2)+'초';
    by('worldSource').textContent=car?multiMatch.evidence(k,car,true):'';
    const info=by('worldModes');
    info.textContent='';
    if(isImm&&car){
      const item=layers.imm[k].find(o=>o.id===car.id&&o.segment===car.segment);
      if(item?.imm){
        const [still,cv,turn,sigma,,held,adjust,parking]=item.imm;
        const fmt=p=>Math.round(p*100)+'%';
        info.textContent='정지 '+fmt(still)+' · 직진 '+fmt(cv)+' · 선회 '+fmt(turn)+
          (held?(adjust?' · 위치 재검증':' · 위치 고정'):'')+(parking?' · 주차열 방향':'');
        info.title='운동 가설별 비중입니다. 차량 존재 확률과 달라요. 필터 위치 표준편차의 제곱합 제곱근 '+sigma.toFixed(2)+'m';
      }
    }
    field.textContent='';
    if(!car||!by('motionCompare').checked)return;
    const fixed=car.status==='stopped', length=fixed?15:6;
    const values=frames.map(layer=>{
      if(k<length)return null;
      const points=[];
      for(let t=k-length;t<=k;t++){
        const o=layer[t].find(a=>a.id===car.id&&a.segment===car.segment);
        if(!o||o.status!==car.status||o.predicted&&!by('motionPredict').checked)return null;
        points.push(position(o,t));
      }
      const [x0,y0]=points[0],[x1,y1]=points[length];
      if(fixed)return Math.hypot(x1-x0,y1-y0);
      const [xm,ym]=points[3],h=poses[k-3][2];
      return Math.abs(Math.cos(h)*(xm-(x0+x1)/2)-Math.sin(h)*(ym-(y0+y1)/2));
    });
    if(values.includes(null)){
      field.textContent='같은 상태의 연속 기록이 필요해요.';
      return;
    }
    const label=fixed?'0.5초 월드 이동':'0.2초 좌우 흔들림';
    const [before,after]=values.map(v=>(v*100).toFixed(1));
    field.innerHTML=label+'　<b>'+before+'</b> → <b>'+after+'</b> cm';
  }

  function bind(){
    toolbar=document.createElement('div');
    toolbar.id='pathExamples';
    toolbar.setAttribute('role','group');
    toolbar.setAttribute('aria-label','차량 전후 비교');
    const motionTools=document.createElement('span');
    motionTools.id='pathMotion';
    motionTools.innerHTML='<strong>차량 운동 전후</strong>';
    toolbar.append(motionTools);
    for(const item of examples){
      const button=document.createElement('button');
      button.id='path_'+item[0];
      button.type='button';
      button.textContent=item[1];
      button.title=item[2]?(item[2]/30).toFixed(2)+'초 · #'+item[3]:'보정 전후를 같은 시점에서 20초 동안 재생';
      button.onclick=()=>jump(item);
      motionTools.append(button);
    }
    if(layers.gap)bindGaps();
    const tools=document.createElement('label');
    tools.innerHTML='<input type="checkbox" id="pathMagnify">선택 차량 확대';
    const loop=document.createElement('button');
    loop.type='button';
    loop.id='pathSlow';
    loop.setAttribute('aria-pressed','false');
    loop.textContent='¼배속 반복';
    loop.onclick=()=>alignedReview.toggleLoop(true);
    const pick=document.createElement('small');
    pick.id='pathPickHint';
    pick.textContent='화면 속 차량을 클릭해 확대';
    toolbar.append(tools,loop,pick);
    bindPicking();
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
    const caution=document.createElement('span');
    caution.id='pathExceptions';
    caution.append('남은 오차');
    for(const sample of [['drift','주차 밀림',369,371,-.80,.32,18],
                         ['entry','진입 흔들림',510,463,2.44,.33,18]]){
      const go=document.createElement('button');
      go.id='path_'+sample[0];
      go.type='button';
      go.textContent=sample[1];
      go.title=(sample[2]/30).toFixed(2)+'초 · #'+sample[3]+' · 보정 뒤 오차가 커진 예시';
      go.onclick=()=>jump(sample);
      caution.append(go);
    }
    details.append(caution);
    const evidence=document.createElement('div');
    evidence.id='gapReading';
    evidence.hidden=true;
    evidence.innerHTML='<span>현재 표시</span><output id="gapPresence"></output>'+
      '<span>최근 7프레임</span><output id="gapCount"></output>';
    details.append(evidence);
    if(layers.multi)multiMatch.bind(toolbar,details,jump);
    if(layers.world)bindWorld();
    details.title='이동은 자차 운동을 뺀 양 끝 위치의 거리입니다. 좌우 흔들림은 두 위치의 중점에서 중간 시각의 차량이 옆으로 벗어난 거리입니다. 실제 위치 오차를 뜻하지 않습니다.';
    details.dataset.motionTitle=details.title;
    const host=by('vTransport')||by('time').parentElement;
    zoom=document.createElement('canvas');
    zoom.id='pathZoom';
    zoom.width=W*2;zoom.height=188;
    zoom.title='양쪽을 같은 배율로 확대합니다. 아래 삼각형은 추정한 차체 바닥 중심입니다. 오른쪽 눈금은 자차 운동을 뺀 직전 0.6초 궤적입니다. 한 칸은 2m이며, 위쪽이 자차 전방입니다.';
    zoom.hidden=true;
    host.after(toolbar,zoom,details);
    if(layers.world)details.after(worldSummary());
  }
  function sync(kind,active,paired){
    if(!toolbar?.isConnected)return;
    by('path_identity')?.setAttribute('aria-pressed',String(active&&paired&&kind==='identity'));
    isGap=kind==='gap';
    isCrossing=kind==='crossing';
    isImm=kind==='imm'||isCrossing;
    isWorld=kind==='world'||isImm;
    isMulti=isWorld||kind==='multi';
    if(owns(kind))frames=modes(kind).map(name=>layers[name]);
    toolbar.hidden=!active||!owns(kind);
    const reviewing=isGap&&paired&&!toolbar.hidden;
    const matching=kind==='multi'&&paired&&!toolbar.hidden;
    const worldPair=isWorld&&paired&&!toolbar.hidden;
    if(layers.world){
      by('path_world').setAttribute('aria-pressed',String(worldPair&&!isImm));
      by('path_imm')?.setAttribute('aria-pressed',String(worldPair&&isImm&&!isCrossing));
      by('path_crossing')?.setAttribute('aria-pressed',String(worldPair&&isCrossing));
      by('worldTools').hidden=!worldPair;
      by('worldStats').hidden=!worldPair;
      if(worldPair)by('worldStats').refresh();
      by('worldReading').hidden=!isWorld||toolbar.hidden;
    }
    if(layers.multi){
      by('path_multi').setAttribute('aria-pressed',String(matching));
      by('multiTools').hidden=!matching;
      by('multiReading').hidden=kind!=='multi'||toolbar.hidden;
      if(!matching)by('multi_cases').value='';
    }
    if(layers.gap){
      by('path_gaps').setAttribute('aria-pressed',String(reviewing));
      by('pathMotion').hidden=reviewing||matching||isWorld;
      by('gapTools').hidden=!reviewing;
      if(!reviewing)by('gap_cases').value='';
      by('gapReading').hidden=!reviewing;
      for(const child of details.children){
        if(!['gapReading','multiReading','worldReading','pathID'].includes(child.id))child.hidden=reviewing||isMulti;
      }
      details.title=isWorld?'월드 이동은 자차 운동을 뺀 차체 중심의 변위입니다. 좌우 흔들림은 0.2초 양 끝 위치를 이은 선에서 중간 시각이 벗어난 거리입니다. 실제 위치 오차와 다릅니다.':
        isMulti?'현재까지 채택한 카메라 관측을 표시합니다. 차체 중심 차이는 두 추정치 사이의 거리입니다.':
        reviewing?'선택한 ID의 표시 횟수입니다. 나무나 건물에 가려질 수 있습니다.':details.dataset.motionTitle;
    }
    by('pathClose').hidden=toolbar.hidden||!paired;
    by('pathClose').textContent=matching?'매칭 후만 보기':'보정 후만 보기';
    details.setAttribute('aria-label',isMulti?'선택한 차량의 운동 상태와 관측 카메라':reviewing?
      '선택한 차량의 표시 횟수 비교':'선택 차량의 최근 0.2초 비교');
    details.hidden=toolbar.hidden||(!paired&&!isMulti)||!by('stableLabels').checked;
    if(!by('stableLabels').checked||isMulti&&!paired)by('pathMagnify').checked=false;
    by('pathSlow').hidden=toolbar.hidden||!paired;
    by('pathPickHint').hidden=toolbar.hidden||(!paired&&!isMulti);
    by('pathPickHint').textContent=paired?'화면 속 차량을 클릭해 확대':'차량을 클릭해 상태와 관측 카메라 확인';
    if(toolbar.hidden||(!paired&&!isMulti))lastPair=null;
    if(layers.world){
      zoom.title='양쪽을 같은 배율로 확대해요. 삼각형은 차체 바닥 중심, 눈금은 자차 운동을 뺀 직전 0.6초의 궤적이에요. 위쪽이 자차 전방이에요.';
    }
    zoom.hidden=!paired||details.hidden||!by('pathMagnify').checked;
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
    let held=0;
    for(let t=k-6;t<=k;t++){
      const o=layer[t].find(a=>a.id===focus.id&&a.segment===focus.segment);
      if(!o||o.predicted&&!by('motionPredict').checked)return null;
      if(o.predicted)held++;
      samples.push(position(o,t));
    }
    const [x0,y0]=samples[0],[xm,ym]=samples[3],[x1,y1]=samples[6];
    const h=poses[k-3][2];
    const bend=Math.cos(h)*(xm-(x0+x1)/2)-Math.sin(h)*(ym-(y0+y1)/2);
    return [Math.hypot(x1-x0,y1-y0),Math.abs(bend),held];
  }
  function describe(k,focus,preferred){
    if(!details||details.hidden)return;
    focusId=focus?.id??(preferred?Number(preferred):undefined);
    frameKey=k;
    if(isWorld){describeWorld(k,focus,focusId);return;}
    if(isMulti){multiMatch.describe(k,focusId,focus);return;}
    if(isGap){
      const predicted=by('motionPredict').checked;
      const entry=(layer,t)=>layer[t].find(o=>o.id===focusId);
      const item=focus||entry(frames[0],k);
      const now=frames.map((layer,i)=>{
        const r=entry(layer,k);
        if(r)return r.predicted?(predicted?'예측':'예측 숨김'):'직접 관측';
        const why=!i&&item&&reasonText[baselineReasons[k].get(focusId+'/'+item.segment)];
        return why?'공백 · '+why:'공백';
      });
      const start=Math.max(0,k-6);
      const count=frames.map(layer=>{
        let n=0;
        for(let t=start;t<=k;t++){
          const car=entry(layer,t);
          if(car&&(predicted||!car.predicted))n++;
        }
        return n+'/'+(k-start+1);
      });
      const show=(id,v)=>by(id).innerHTML='<b>'+v[0]+'</b> → <b>'+v[1]+'</b>';
      by('pathID').textContent=(focusId===undefined?'선택한 차량 없음':'#'+focusId)+' · '+(k/30).toFixed(2)+'초';
      show('gapPresence',now);
      show('gapCount',count);
      return;
    }
    by('pathID').textContent=focus?'#'+focus.id+' · '+(k/30).toFixed(2)+'초':'표시할 차량 없음';
    const values=frames.map(f=>metrics(f,k,focus));
    if(values[0])by('pathID').textContent+=' · 관측 '+(7-values[0][2])+'/7';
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
    const step=isWorld&&car.status==='stopped' ? .5 : 2;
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
    let separate=false;
    for(let i=k-1;i>=Math.max(0,k-18);i--){
      const pt=layer[i].find(v=>v.id===car.id&&v.segment===car.segment);
      if(!pt||pt.predicted&&!by('motionPredict').checked){
        if(!isMulti)break;
        separate=true;
        continue;
      }
      const [px,py]=position(pt,i),dx=px-ax,dy=py-ay;
      const u=20/step*(c*dx-s*dy),v=-20/step*(s*dx+c*dy);
      if(separate){ctx.moveTo(u,v);ctx.fillRect(u-1,v-1,3,3);separate=false;}
      else ctx.lineTo(u,v);
    }
    ctx.stroke();
    ctx.beginPath();ctx.arc(0,0,4.2,0,Math.PI*2);ctx.fill();
    if(isCrossing){
      // Vehicle orientation can disagree with the displacement of a noisy track.
      ctx.save();
      ctx.rotate(car.pose[2]);
      ctx.beginPath();
      ctx.moveTo(0,-34);ctx.lineTo(-9,-16);ctx.lineTo(0,-20);ctx.lineTo(9,-16);
      ctx.closePath();
      ctx.lineWidth=2;ctx.strokeStyle='#07131a';ctx.stroke();ctx.fill();
      ctx.restore();
    }
    ctx.restore();
    ctx.fillStyle='#dceee9';ctx.font='15px "Malgun Gothic",sans-serif';
    ctx.fillText('0.6초 궤적 · 칸당 '+step+'m',x-78,23);
    if(isCrossing){
      const degrees=Math.round(180/Math.PI*Math.atan2(Math.sin(car.pose[2]),Math.cos(car.pose[2])));
      ctx.fillStyle='#07131a';ctx.fillRect(x-80,y+41,160,27);
      ctx.fillStyle=color;ctx.font='bold 15px "Malgun Gothic",sans-serif';
      ctx.fillText('차체 방향  '+(degrees>0?'+':'')+degrees+'°',x-70,y+60);
    }
  }
  function finish(c,index,k){
    lastPair=toolbar&&!toolbar.hidden&&(by('motionCompare').checked?view.width===2*W:isMulti&&view.width===W)?{c,index,k}:null;
    if(lastPair&&isWorld){
      for(const [key,,t,id] of worldExamples)by('world_'+key)?.setAttribute('aria-pressed',String(t===k&&id===focusId));
    }
    if(lastPair&&isGap){
      const menu=by('gap_cases');
      if(menu.value!==''&&gapCases[Number(menu.value)][2]!==k)menu.value='';
    }
    if(!zoom||zoom.hidden||view.width!==W*2)return;
    const ctx=zoom.getContext('2d');
    ctx.fillStyle='#0c171e';ctx.fillRect(0,0,W*2,zoom.height);
    ctx.font='19px "Malgun Gothic",sans-serif';ctx.fillStyle='#cad7dc';
    const pair=frames.map((layer,i)=>{
      const o=!i&&isMulti&&!isWorld?multiMatch.original(k,focusId):layer[k].find(car=>car.id===focusId);
      return o&&(!o.predicted||by('motionPredict').checked)?o:null;
    });
    const present=pair.filter(Boolean);
    zoom.dataset.frame=k;
    zoom.dataset.before=pair[0]?.id??'';
    zoom.dataset.after=pair[1]?.id??'';
    zoom.dataset.visible='false';
    zoom.dataset.focus=focusId??'';
    if(frameKey!==k||!present.length){
      ctx.fillText('이 시각에는 선택한 차량이 없습니다. 차량을 다시 선택하거나 다른 시각으로 이동하세요.',24,98);
      return;
    }
    // A gap on one side must leave its image intact. Take the common crop
    // from the only present pose, with no lookup at neighbouring times.
    const loc=present.map(o=>{
      const p=hasSourceCamera()?o.capturePose:o.pose;
      const q=world(p[0],p[1],o.body.size[2]*.47,index).map((a,i)=>a-c.eye[i]);
      const z=dot(q,c.f);
      return [W/2+F*dot(q,c.r)/z,H/2-F*dot(q,c.u)/z,z];
    });
    const inFrame=([u,v,z])=>z>.5&&u>=0&&u<W&&v>=0&&v<H;
    // A cropped pillar observation may contain a visible nose or tail even
    // though the box centre is outside the image. Use the current visible
    // extent for framing only. Keep markers on the real projected centre.
    const framing=loc.map((point,i)=>{
      if(!isMulti||inFrame(point)||point[2]<=.5)return point;
      const car=present[i],p=hasSourceCamera()?car.capturePose:car.pose;
      const [width,length,height]=car.body.size,cs=Math.cos(p[2]),sn=Math.sin(p[2]);
      let left=W,right=0,top=H,bottom=0;
      for(const a of [-width/2,width/2])for(const b of [-length/2,length/2])for(const z of [0,height]){
        const q=world(p[0]+cs*a+sn*b,p[1]-sn*a+cs*b,z,index).map((x,j)=>x-c.eye[j]);
        const depth=dot(q,c.f);
        if(depth<=.5)continue;
        const u=W/2+F*dot(q,c.r)/depth,v=H/2-F*dot(q,c.u)/depth;
        left=Math.min(left,u);right=Math.max(right,u);top=Math.min(top,v);bottom=Math.max(bottom,v);
      }
      return right>left&&bottom>top?[(left+right)/2,(top+bottom)/2,point[2]]:point;
    });
    const screen=framing.filter(inFrame);
    const visible=screen.length>0;
    const [x,y,d]=visible?screen[0].map((v,i)=>screen.length===1?v:(v+screen[1][i])/2):[W/2,H/2,1];
    zoom.dataset.visible=String(visible);
    // Same crop centre and pixel scale on both halves. Never move an
    // individual image to make its tracked car line up with the other.
    const w=W-176,h=zoom.height;
    let scale=Math.min(5,Math.max(1,74*d/(F*present[0].body.size[2])));
    if(screen.length===2&&isMulti){
      const span=i=>Math.abs(screen[0][i]-screen[1][i]);
      scale=Math.min(scale,(w-48)/Math.max(1,span(0)),(h-72)/Math.max(1,span(1)));
    }
    scale=Math.max(w/W,h/H,scale);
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
      if(visible&&car){
        // The marker belongs to the diagnostic crop only, even if a
        // Gaussian hides the actual vehicle from this viewing direction.
        const p=hasSourceCamera()?car.capturePose:car.pose;
        const ground=world(p[0],p[1],0,index).map((a,i)=>a-c.eye[i]);
        const range=dot(ground,c.f);
        const u=(W/2+F*dot(ground,c.r)/range-sx)*scale;
        const v=(H/2-F*dot(ground,c.u)/range-sy)*scale;
        if(range>.5&&u>8&&u<w-8&&v>=3&&v<h-15){
          ctx.save();ctx.translate(off+u,v);
          ctx.fillStyle=color;ctx.strokeStyle='#031318';ctx.lineWidth=1.4;
          ctx.beginPath();ctx.moveTo(0,1);ctx.lineTo(6,12);ctx.lineTo(-6,12);
          ctx.closePath();ctx.fill();ctx.stroke();ctx.restore();
        }
      }
      const name=isMulti&&!isWorld?(side?'매칭 후':'매칭 전'):(side?'보정 후':'보정 전');
      const number=isMulti&&!car?'':'   #'+(car?.id??focusId);
      const part=isMulti&&car&&visible&&!inFrame(loc[present.indexOf(car)])?
        (inFrame(framing[present.indexOf(car)])?' · 일부':' · 화면 밖'):'';
      const motion=isMulti&&car?' · '+multiMatch.stateText[car.status]:'';
      const label=name+number+'   '+(!car?'표시 없음':car.predicted?'예측':'관측')+motion+part+(visible?'   ×'+scale.toFixed(1):'');
      ctx.font='bold 16px "Malgun Gothic",sans-serif';
      ctx.fillStyle='#081419eb';ctx.fillRect(off,0,ctx.measureText(label).width+24,31);
      ctx.fillStyle=color;ctx.fillText(label,off+10,22);
      if(car)plot(ctx,k,frames[side],car,off,color);
      else{
        const reason=!side&&!isMulti&&reasonText[baselineReasons[k].get(focusId+'/'+present[0].segment)];
        ctx.fillText(isMulti?'연결 없음':'표시 공백',off+w+19,85);
        ctx.fillStyle='#cad7dc';ctx.font='15px "Malgun Gothic",sans-serif';
        ctx.fillText(isMulti?'같은 관측을 찾지 못함':reason||'이 시각의 기록 없음',off+w+19,110);
      }
    }
    if(!visible)return;
    overlay.save();overlay.lineWidth=1.8;
    for(const off of [0,W]){
      overlay.strokeStyle=off?'#89e5cf':'#ffd392';
      overlay.beginPath();
      const own=pair[Number(off>0)];
      const [cx,cy,depth]=isMulti&&own?loc[present.indexOf(own)]:[x,y,d];
      if(depth<=.5||cx<0||cx>=W||cy<0||cy>=H)continue;
      overlay.save();
      overlay.rect(off,0,W,H);overlay.clip();overlay.beginPath();
      const r=Math.max(14,.9*F*(own||present[0]).body.size[2]/Math.max(1,depth));
      for(const sign of [-1,1]){
        const px=off+cx+sign*r;
        overlay.moveTo(px-4*sign,cy-8);overlay.lineTo(px,cy-8);
        overlay.lineTo(px,cy+8);overlay.lineTo(px-4*sign,cy+8);
      }
      overlay.stroke();overlay.restore();
    }
    overlay.restore();
  }
  function magnified(){return !!zoom&&!zoom.hidden;}
  return {prepare,sync,owns,modes,describe,finish,magnified};
})();
