/* The atlas is baked on the COLMAP ground plane. Raw camera crops are
   loaded only in the separate registration inspector. */
const fixedSurface=(()=>{
  const cfg=window.hw4FixedRoad;
  const atlas={
    path:'fixed_calibration/approved_priority/',maps:window.approvedMaps=[],
    pages:window.approvedTiles=[],cache:new Map(),activeKey:-1,tiles:[],previousTiles:new Map()
  };
  let ready;
  async function init(){
    await Promise.all(['policy.js','world_road_delta.js'].map(name=>script(atlas.path+name)));
    const p=window.hw4AtlasPolicy;
    if(p.calibration!==cfg.sha256||p.trajectory!==cfg.inputs['trajectory.csv']||
       p.cell_m!==.04||!p.locked||p.keys.length!==40||p.keys.some((seq,i)=>seq!==cfg.clock.first_seq+18*i))
      throw Error('사진 노면의 캘리 또는 궤적이 다릅니다.');
    atlas.delta=window.approvedDelta;
    await initWorldRoad(atlas);
  }
  async function prepare(index){
    await(ready??=init());
    await loadTiles(Math.floor(index/9),atlas);
  }
  function forFrame(index){
    if(atlas.activeKey!==Math.floor(index/9))throw Error('사진 노면과 장면 시각이 다릅니다.');
    view.dataset.road=cfg.sha256;
    view.dataset.roadFrame=String(playbackIndex(index));
    view.dataset.roadKey=String(atlas.activeKey);
    return atlas;
  }
  async function registerFloor(bytes){
    await script('fixed_calibration/joint_fit/final_ground.js');
    const fg=window.finalGround;
    if(fg?.calibration!==cfg.sha256||fg.stride!==28||bytes.byteLength!==fg.count*28||
       !Number.isInteger(fg.background_unchanged)||fg.background_unchanged<=0||fg.background_unchanged>=fg.count)
      throw Error('장면과 노면 캘리가 다릅니다.');
    const packed=atob(fg.packed);
    if(packed.length!==fg.n*28)throw Error('노면 가우시안 파일이 손상되었습니다.');
    const raw=new Uint8Array(packed.length);
    for(let i=0;i<raw.length;i++)raw[i]=packed.charCodeAt(i);
    const src=new Uint32Array(raw.buffer),dst=new Uint32Array(bytes),mask=new Uint8Array(fg.count);
    for(let i=0;i<src.length;i+=7){
      const id=src[i];
      if(id<fg.background_unchanged||id>=fg.count||mask[id])throw Error('노면 가우시안 ID를 확인해 주세요.');
      for(let j=0;j<6;j++)dst[id*7+j]=src[i+j+1];
      mask[id]=1;
    }
    window.hw4PatchedFloor=mask;
    delete fg.packed;
  }
  function preload(key){if(atlas.delta)warmNext(key,atlas)}
  return {prepare,forFrame,registerFloor,preload};
})();
