// PMV1 is a data-only table. No scripts, weights, tokenizers or network requests.
export const topics = ['World','Sports','Business','Science/Technology'];
export function unpack(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.length<6 || bytes.length>1048576 ||
      String.fromCharCode(...bytes.subarray(0,4))!=='PMV1') throw Error('Invalid PMV1 file');
  const count=bytes[4]+256*bytes[5], table=new Map();
  const values=new Int8Array(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  let pos=6;
  for(let i=0;i<count;i++) {
    const n=bytes[pos++];
    if(!n || n<2 || n>24 || pos+n+4>bytes.length) throw Error('Invalid PMV1 record');
    const word=String.fromCharCode(...bytes.subarray(pos,pos+n));
    if(!/^[a-z]+$/.test(word) || table.has(word)) throw Error('Invalid word');
    pos+=n;
    table.set(word,values.subarray(pos,pos+4));
    pos+=4;
  }
  if(!count || pos!==bytes.length) throw Error('Invalid PMV1 length');
  return table;
}
export function classify(table,text) {
  const tokens=(Array.from(text.slice(0,8192)).slice(0,4096).join('').match(/[a-zA-Z]{2,24}/g)||[]).slice(0,32);
  const unique=new Set(tokens.map(w=>w.toLowerCase()));
  const scores=[0,0,0,0], matches=[];
  for(const word of unique) {
    const row=table.get(word);
    if(!row) continue;
    matches.push(word);
    for(let j=0;j<4;j++) scores[j]+=row[j];
  }
  const peak=Math.max(...scores);
  const id=scores.indexOf(peak)===scores.lastIndexOf(peak)?scores.indexOf(peak):-1;
  return {id, scores, matches};
}
