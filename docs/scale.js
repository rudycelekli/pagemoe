async function renderScale(){
  const picks=$('scale-models'), task=$('scale-task'), ram=$('scale-ram'), disk=$('scale-disk');
  const gb=n=>(n/1e9).toFixed(2)+' GB', mib=n=>(n/2**20).toFixed(1)+' MiB';
  const sec=n=>(n/1000).toFixed(2)+' s';
  const make=(tag,value)=>{const el=document.createElement(tag);el.textContent=value;return el};
  let key='qwen3-32b';
  try{
    const study=await (await fetch('./scale.json')).json();
    function fit(){
      const available=Number(ram.value), space=Number(disk.value);
      const c=study.capital.models[key], weights=c.plan.weight_bytes;
      const required=(weights+11422654)/2**30+0.5;
      text('scale-ram-value',available+' GiB');text('scale-disk-value',space+' GiB');
      let command='pagemoe fit '+key+' --cache .cache';
      let message='Allow '+(Math.ceil(required*100)/100).toFixed(2)+' GiB of free disk including the reserve. ';
      if(space<required)message+='Choose a larger drive, split the cache across drives or try a smaller model.';
      else if(available<0.25)message+='Too little estimated free RAM to start auto mode.';
      else{
        const [windowMiB,tile]=available<0.5?[1,8]:available<1?[2,16]:available<2?[4,32]:
          weights>available*2**29?[16,64]:[8,32];
        message+='Auto starts with a '+windowMiB+' MiB buffer and up to '+tile+' prompt positions per pass. ';
        message+=weights>available*2**30?'The weights exceed available RAM. Repeated disk reads may be slow.':'The weights alone may fit in the file cache.';
        command+='\npagemoe chat '+key+' --cache .cache --auto --stats';
      }
      text('scale-fit',message);text('scale-command',command);
    }
    function show(){
      const d=study[task.value].models[key], [a,b]=d.trials;
      for(const button of picks.children)button.setAttribute('aria-pressed',String(button.value===key));
      text('scale-name','Qwen3 '+key.slice(6).toUpperCase());
      const bars=$('scale-bars'),w=d.plan.weight_bytes,h=d.ram_bytes;
      bars.replaceChildren();
      for(const [label,n,unit] of [['Checkpoint',w,gb],['Machine RAM',h,gb],['Peak process RSS',a.peak_rss_bytes,mib]]){
        const line=make('div',''),bg=make('div',''),bar=make('i','');
        line.className='line';line.append(make('span',label),make('b',unit(n)));
        bg.className='scale-track';bar.style.width=100*n/Math.max(w,h)+'%';bg.append(bar);bars.append(line,bg);
      }
      text('scale-gap',d.plan.shards+' weight file'+(d.plan.shards===1?'':'s')+' · '+d.plan.window_mib+' MiB buffer · '+d.cpus+' logical CPUs');
      text('scale-first',sec(a.first_ms));text('scale-total',sec(a.total_ms));
      text('scale-prompt',d.prompt);text('scale-answer',a.output);
      const same=[a,b].every(t=>JSON.stringify(t.ids)===JSON.stringify(d.reference_ids));
      text('scale-parity',(same?'Both settings matched NumPy':'Mismatch')+' · '+a.ids.length+' emitted token'+(a.ids.length===1?'':'s')+
        (a.ids.length===(d.limit||2)?' · output limit reached':' · model stopped'));
      text('scale-setup','Before timing · '+d.download_s.toFixed(1)+' s download + '+d.load_s.toFixed(1)+' s load');
      $('scale-ci').href='https://github.com/rudycelekli/pagemoe/actions/runs/'+study[task.value].run+'/job/'+d.job;
      const n=d.input_ids.length;
      text('scale-trade','The '+n+' prompt positions took '+Math.ceil(n/b.tile)+' passes with the original width and '+
        Math.ceil(n/a.tile)+' with the wider setting. Each generated step after that still scans weights.');
      const table=$('scale-results');table.replaceChildren();
      function row(...cells){for(const value of cells)table.append(make('span',value))}
      row('Metric','Width '+b.tile,'Width '+a.tile);
      for(const [name,k,unit] of [['First token','first_ms',sec],['Total time','total_ms',sec],
        ['Decode tok/s','decode_tps',x=>x.toFixed(3)],['Bytes requested','payload_bytes',gb],
        ['Storage reads','storage_read_bytes',gb],['Peak RSS','peak_rss_bytes',mib]]){
        row(name,...[b,a].map(t=>t[k]==null?'—':unit(t[k])));
      }
      fit();
    }
    for(const name of Object.keys(study.capital.models)){
      const b=make('button',name.slice(6).toUpperCase());b.value=name;
      b.onclick=()=>{key=name;show()};picks.append(b);
    }
    task.onchange=show;ram.oninput=disk.oninput=fit;show();
  }catch{text('scale-models','Could not load the scale study. Please reload.')}
}
