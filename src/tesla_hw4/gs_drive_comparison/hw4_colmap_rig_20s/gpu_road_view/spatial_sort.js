// Installed in the sort worker after its reference counting sort.
function useSpatialSort() {
  const referenceSort = self.onmessage;
  const side = 4;
  let xyz, cells, runs, depths, visibleIds, firstInVoxel, firstPrefix, sampleRank, countedPrefix=-1;
  let bucketOffsets, bucketIds, selectedWords;
  const bins = new Uint32Array(8192);

  function build(points, materials) {
    xyz = points;
    const count = xyz.length / 3;
    depths = new Uint16Array(count);
    visibleIds = new Uint32Array(count);
    // Runs are stored in acquisition order. This also preserves the original
    // draw order when overlapping transparent splats have the same depth bin.
    const lookup = new Map(), spans = [];
    const voxels=new Set();
    firstInVoxel=new Uint8Array(count);
    firstPrefix=new Uint32Array(count+1);
    sampleRank=new Uint8Array(count);
    cells = [];
    let last = -1;
    for (let i = 0; i < count; i++) {
      const k = 3*i, x = Math.floor(xyz[k]/side), y = Math.floor(xyz[k+1]/side), z = Math.floor(xyz[k+2]/side);
      // A 4 m cell contains 16^3 quarter-metre voxels. Protect the first
      // observation of each material in each voxel, in acquisition order.
      const key = x + ',' + y + ',' + z;
      let cell = lookup.get(key);
      if (cell === undefined) {
        cell = cells.length;
        lookup.set(key, cell);
        cells.push({x:(x+.5)*side, y:(y+.5)*side, z:(z+.5)*side, visible:false,count:0,first:0});
      }
      const voxel=((Math.floor(xyz[k]*4)&15)*16+(Math.floor(xyz[k+1]*4)&15))*16+(Math.floor(xyz[k+2]*4)&15);
      const key3d=(cell*4096+voxel)*4+materials[i];
      if(materials[i]!==3 && !voxels.has(key3d)){voxels.add(key3d);firstInVoxel[i]=1;}
      firstPrefix[i+1]=firstPrefix[i]+firstInVoxel[i];
      let hash=i^(i>>>16);
      hash=Math.imul(hash,0x21f0aaad);hash=Math.imul(hash^(hash>>>15),0x735a2d97);
      sampleRank[i]=(hash^(hash>>>15))>>>24;
      if (last !== cell) {
        spans.push(i,cell);
        last = cell;
      }
    }
    spans.push(count,0);
    runs = new Uint32Array(spans);
    // Each cell stores eight rank bands per material priority. Sparse preview
    // selections can skip entire bands; IDs inside a band are chronological.
    bucketOffsets=new Uint32Array(cells.length*16+1);
    bucketIds=new Uint32Array(count);
    selectedWords=new Uint32Array(Math.ceil(count/32));
    function bucket(i,cell){return cell*16+firstInVoxel[i]*8+(sampleRank[i]>>>5);}
    for(let j=0;j+2<runs.length;j+=2){
      for(let i=runs[j];i<runs[j+2];i++)bucketOffsets[bucket(i,runs[j+1])+1]++;
    }
    for(let j=1;j<bucketOffsets.length;j++)bucketOffsets[j]+=bucketOffsets[j-1];
    const cursor=bucketOffsets.slice();
    for(let j=0;j+2<runs.length;j+=2){
      for(let i=runs[j];i<runs[j+2];i++)bucketIds[cursor[bucket(i,runs[j+1])]++]=i;
    }
    self.postMessage({firstInVoxel});
  }

  self.onmessage = ({data:m}) => {
    if (m.xyz) {
      referenceSort({data:m});
      build(m.xyz,m.materials);
      return;
    }
    if (m.reference) return referenceSort({data:m});
    const {eye,dir,right,up,horizontal,vertical,n} = m;
    if(m.preview && countedPrefix!==n){
      for(const c of cells){c.count=0;c.first=0;}
      for(let j=0;runs[j]<n;j+=2){
        const start=runs[j],end=Math.min(runs[j+2],n),c=cells[runs[j+1]];
        c.count+=end-start;c.first+=firstPrefix[end]-firstPrefix[start];
      }
      countedPrefix=n;
    }
    let unique=0,repeated=0;
    const planes = [dir];
    for (const [axis,slope] of [[right,horizontal],[up,vertical]]) {
      for (const sign of [-1,1]) planes.push(dir.map((v,i)=>slope*v+sign*axis[i]));
    }
    // Support of a 4 m cube along each plane normal, with a roundoff margin.
    const support = planes.map(p=>.5*side*(Math.abs(p[0])+Math.abs(p[1])+Math.abs(p[2]))+.001);
    for (const cell of cells) {
      const x=cell.x-eye[0], y=cell.y-eye[1], z=cell.z-eye[2];
      cell.visible = planes.every((p,i)=>p[0]*x+p[1]*y+p[2]*z+support[i]>=(i===0?.4:0));
      const range2 = x*x+y*y+z*z;
      // Use a stable subset per cell across frames while the camera moves.
      cell.mask = !m.preview ? 0 : range2>160*160 ? 7 : range2>96*96 ? 3 : range2>48*48 ? 1 : 0;
      if(m.preview && cell.visible){
        unique+=cell.first/(cell.mask+1);repeated+=(cell.count-cell.first)/(cell.mask+1);
      }
    }
    // Keep the existing distance LOD in light views. In dense views give
    // first observations additional weight within the same frame budget.
    const candidates=unique+repeated;
    const budget=m.previewBudget??Math.max(46000,90000-.3*Math.max(0,candidates-90000));
    const repeatRate=Math.min(1,budget/Math.max(1,2*unique+repeated));
    const firstRate=Math.min(1,2*repeatRate);
    const extraRate=Math.min(1,(budget-unique*firstRate)/Math.max(1,repeated));
    bins.fill(0);
    let size=0;
    function addDepth(i){
      const k=i*3, z=xyz[k]*dir[0]+xyz[k+1]*dir[1]+xyz[k+2]*dir[2]-m.offset;
      const bin=Math.min(8191,Math.max(0,Math.floor(z*60)));
      bins[bin]++;
      depths[size]=bin;
      visibleIds[size++]=i;
    }
    if(m.preview && extraRate<.65){
      for(let c=0;c<cells.length;c++){
        const cell=cells[c];
        if(!cell.visible||!cell.count)continue;
        for(let priority=0;priority<2;priority++){
          const limit=(priority?firstRate:extraRate)*256-.5,base=c*16+priority*8;
          for(let band=0;band<8 && band*32<limit;band++){
            const end=bucketOffsets[base+band+1];
            for(let j=bucketOffsets[base+band];j<end;j++){
              const i=bucketIds[j];
              if(i>=n)break;
              if(sampleRank[i]>=limit || (((Math.imul(i,0x9e3779b1)>>>24)&cell.mask)!==0))continue;
              selectedWords[i>>>5]|=1<<(i&31);
            }
          }
        }
      }
      // Revisit selected IDs in acquisition order to preserve depth-bin ties.
      for(let w=0;w<Math.ceil(n/32);w++){
        let bits=selectedWords[w];
        if(!bits)continue;
        selectedWords[w]=0;
        while(bits){const bit=bits&-bits;addDepth(w*32+31-Math.clz32(bit));bits^=bit;}
      }
    }else for (let j=0; runs[j]<n; j+=2) {
      const cell=cells[runs[j+1]];
      if (!cell.visible) continue;
      const end=Math.min(runs[j+2],n);
      for (let i=runs[j]; i<end; i++) {
        if (cell.mask && ((Math.imul(i,0x9e3779b1)>>>24)&cell.mask)) continue;
        if(extraRate<1 && m.preview){
          const rank=(sampleRank[i]+.5)/256;
          if(rank>=(firstInVoxel[i]?firstRate:extraRate))continue;
        }
        addDepth(i);
      }
    }
    let offset=0;
    for(let b=bins.length-1;b>=0;b--){
      const count=bins[b]; bins[b]=offset; offset+=count;
    }
    const order=new Uint32Array(size);
    for(let j=0;j<size;j++) order[bins[depths[j]]++]=visibleIds[j];
    self.postMessage({order,firstRate,extraRate},[order.buffer]);
  };
}
