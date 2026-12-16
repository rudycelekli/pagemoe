// Predict from only the first router slab. No access to the file index,
// saved routes, later logits or outputs. Favor earlier consumers on ties.
export function forecast(rows,bias){
  const votes=new Map();
  for(const row of rows){
    if(row.length!==32||bias.length!==32)throw Error('Expected one gate slab');
    let best=-Infinity,id=-1;
    for(let i=0;i<32;i++){
      const score=1/(1+Math.exp(-row[i]))+bias[i];
      if(score>best){best=score;id=i;}
    }
    if(id<0)throw Error('Invalid provisional gate');
    votes.set(id,(votes.get(id)||0)+1);
  }
  return [...votes].sort(([a,x],[b,y])=>y-x||a-b)[0][0];
}

// A single extra read can cross expert boundaries. Predictions confer no
// authority to run an expert. The actual queue consumes or drops the packet.
export function lookahead(issue){
  let entry=null;
  return {
    start(id,pages){
      if(entry||!pages)return false;
      entry={id,pages,packet:issue(pages)};
      return true;
    },
    take(id,pages){
      if(entry?.id!==id)return null;
      if(entry.pages!==pages)throw Error('Prefetch range mismatch');
      const {packet}=entry;
      entry=null;
      return packet;
    },
    async drain(){
      const old=entry;
      entry=null;
      if(old)await old.packet.pending;
    }
  };
}
