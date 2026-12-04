// Embedded into index.html so existing local servers can serve the updated UI.
function groundingMessages(result){
  const messages=[];
  if(!(result.grounding||[]).length)messages.push('이 모델·영상 조합의 영역 가림 검사는 아직 실행되지 않았거나 연결을 확인할 수 없습니다.');
  for(const record of result.grounding||[]){
    if(!record.checks.length){messages.push('유효한 예측 상자가 없어 영역 가림 비교를 하지 못했습니다. 검사를 통과했다는 뜻은 아닙니다.');continue;}
    for(const check of record.checks)messages.push(check.status?'비교 영역을 확보하지 못해 판단할 수 없습니다.':`표시 ${check.box.id}: 해당 영역을 가린 뒤 ${check.retained_after_predicted_region_mask?'유지':'사라짐'}, 같은 크기의 다른 영역을 가린 뒤 ${check.retained_after_control_region_mask?'유지':'사라짐'}`);
  }
  if(result.grounding_rejected_reports)messages.push(`입력·모델·응답 연결을 확인하지 못한 비교 기록 ${result.grounding_rejected_reports}건은 표시하지 않았습니다.`);
  messages.push('영상 변경에 대한 반응이며 검출의 정답 여부를 보증하지 않습니다.');
  return messages;
}

function createInspectionUI(document,fetcher,ImageClass){
  const $=id=>document.getElementById(id);
  let token='',result=null,picture=null,selected=0,epoch=0,readyIds=[],items=[];
  function refreshAvailability(){
    readyIds=items.filter(item=>item.gradcam_ready).map(item=>item.image_id);
    $('cam-example').disabled=!readyIds.length;$('cam-example').textContent=`Grad-CAM 있는 영상 (${readyIds.length})`;
    for(const option of $('image').children){
      const item=items.find(item=>item.image_id===option.value);
      if(item)option.textContent=`${item.image_id} · ${item.material}${item.gradcam_ready?' · Grad-CAM 준비':''}`;
    }
  }
  function reset(){
    result=null;picture=null;selected=0;$('save').disabled=true;$('cam-toggle').disabled=true;$('cam-toggle').checked=false;
    $('cam-state').textContent='영상과 Grad-CAM을 확인하는 중입니다.';
    const canvas=$('view');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
    $('raw').textContent='';$('coverage').textContent='';$('boxes').replaceChildren();$('evidence').textContent='상자 번호를 선택해 주세요.';
    $('decision').textContent='연구용 결과입니다. 합부 판정과 안전 확인에 사용할 수 없습니다.';
    $('grounding').textContent='결과를 불러오는 중입니다.';$('gradcam').textContent='설명할 출력을 선택해 주세요.';
    $('cam-legend').className='hidden';$('saved').textContent='메모는 학습 정답을 자동으로 바꾸지 않습니다.';$('note').value='';
  }
  function activeMap(){return (result?.gradcam||[]).find(map=>selected==='empty_defects'?map.target?.kind==='predicted_empty_defects_list_mean_log_probability':map.box_id===selected);}
  function showCam(label){
    const map=activeMap();$('cam-toggle').checked=false;$('cam-toggle').disabled=map?.status!=='generated';$('cam-legend').className='hidden';
    $('cam-state').textContent=map?.status==='generated'?'Grad-CAM 준비됨 · 위 체크박스를 바로 켤 수 있습니다.':map?.status==='no_positive_attribution'?'강조할 영역이 없어 겹쳐 보기를 사용할 수 없습니다.':'이 영상·출력의 Grad-CAM은 아직 생성되지 않았습니다.';
    $('cam-toggle').title=$('cam-state').textContent;
    $('gradcam').textContent=!map?`${label}의 Grad-CAM은 아직 생성하지 않았거나 연결을 확인할 수 없습니다.`:map.status==='no_positive_attribution'?`${label}에 대해 양의 기여가 나타나지 않았습니다. 강조할 영역이 없으며 검사를 통과했다는 뜻은 아닙니다.`:`${label}에 대한 Grad-CAM입니다. 겹쳐 보기를 켜면 영상 위에 표시합니다.`;
    if(selected==='empty_defects'){
      $('gradcam').textContent+=' 결함 목록을 비워 낸 응답의 설명이며, 실제로 결함이 없다는 확인은 아닙니다.';
      if(map?.objective_token_text)$('gradcam').textContent+=` 설명 대상 토큰: ${JSON.stringify(map.objective_token_text)}.`;
      if(map?.shared_boundary_punctuation)$('gradcam').textContent+=' 빈 목록과 같은 토큰에 묶인 문장부호도 설명 대상에 포함돼 있습니다.';
    }
    if(result.gradcam_rejected_reports)$('gradcam').textContent+=` 연결을 확인하지 못한 Grad-CAM 기록 ${result.gradcam_rejected_reports}건은 제외했습니다.`;
    draw();
  }
  function draw(){
    if(!picture||!result)return;
    const canvas=$('view');canvas.width=result.width;canvas.height=result.height;const context=canvas.getContext('2d');context.drawImage(picture,0,0);
    const map=activeMap();
    if($('cam-toggle').checked&&map?.status==='generated'){
      const layer=document.createElement('canvas');layer.width=map.patch_grid[1];layer.height=map.patch_grid[0];const paint=layer.getContext('2d');
      for(let y=0;y<layer.height;y++)for(let x=0;x<layer.width;x++){const v=map.heatmap[y][x];paint.fillStyle=`rgba(255,${Math.round(220*(1-v))},0,${v*.65})`;paint.fillRect(x,y,1,1);}
      context.imageSmoothingEnabled=true;context.drawImage(layer,0,0,canvas.width,canvas.height);
    }
    for(const box of result.boxes){context.strokeStyle=box.id===selected?'#ffe368':'#42e5cf';context.lineWidth=box.id===selected?5:3;const [a,b,c,d]=box.bbox;context.strokeRect(a,b,c-a,d-b);context.fillStyle=context.strokeStyle;context.font='bold 24px sans-serif';context.fillText(String(box.id),a+3,Math.max(26,b-5));}
  }
  function showEvidence(box){
    if(!result||!result.boxes.includes(box))return;
    selected=box.id;const target=$('evidence');target.replaceChildren();const p=document.createElement('p');p.textContent=box.description;target.append(p);
    for(const rule of box.evidence.rule_candidates){
      const source=document.createElement('div');source.className='source';
      const cited=(box.evidence.model_cited_candidates||[]).includes(rule.clause_id)?'모델 인용에도 포함됨':'재질·결함 종류로 찾은 후보';
      source.textContent=`${rule.clause_id} · ${cited}\n${rule.source_doc} ${rule.source_page}쪽 / ${rule.source_table_id}\n${rule.source_row_label}: ${rule.limit_expr}\n측정량: ${rule.measure} · ${rule.aggregation}\n조건: ${rule.conditions||'별도 조건 정보 없음'}`;source.style.whiteSpace='pre-line';target.append(source);
    }
    if(!box.evidence.rule_candidates.length){const note=document.createElement('p');note.textContent='이 재질·결함에 연결된 기준이 없습니다.';target.append(note);}
    showCam(`표시 ${box.id} · ${box.name} 코드 생성`);
  }
  function showEmptyOutput(){
    if(!result?.empty_defects_output)return;
    selected='empty_defects';$('evidence').textContent='모델이 결함 목록을 빈 채로 출력했습니다. 실제 결함이 없음을 확인한 결과가 아니며, 연결할 예측 상자나 기준 후보가 없습니다.';
    showCam('결함 목록을 비워 낸 출력');
  }
  async function choose(){
    const request=++epoch,id=$('image').value,round=$('round').value||'latest';reset();if(!id)return;
    $('state').textContent='선택한 영상과 모델 결과를 불러오는 중입니다.';
    try{
      const response=await fetcher('/api/result?id='+encodeURIComponent(id)+'&round='+encodeURIComponent(round));const next=await response.json();
      if(request!==epoch)return;if(!response.ok)throw Error(next.error||'결과를 불러오지 못했습니다.');
      if(next.image_id!==id)throw Error('선택한 영상과 모델 결과가 다릅니다.');
      if(round!=='latest'&&next.round!==Number(round))throw Error('선택한 라운드와 모델 결과가 다릅니다.');
      const loaded=new ImageClass();await new Promise((resolve,reject)=>{loaded.onload=resolve;loaded.onerror=()=>reject(Error('영상을 불러오지 못했습니다.'));loaded.src='/api/image?id='+encodeURIComponent(id)+'&round='+next.round;});
      if(request!==epoch)return;
      if(loaded.naturalWidth!==next.width||loaded.naturalHeight!==next.height)throw Error('영상 크기와 결과의 좌표 기준이 다릅니다.');
      result=next;picture=loaded;$('save').disabled=result.is_latest===false;
      if(result.is_latest===false)$('saved').textContent='이전 라운드의 읽기 화면입니다. 메모는 최신 완료 모델에서 남겨 주세요.';
      const catalogItem=items.find(item=>item.image_id===id);
      if(catalogItem){catalogItem.gradcam_ready=(result.gradcam||[]).some(map=>map.status==='generated');catalogItem.round=result.round;refreshAvailability();}
      $('state').textContent=`${result.round===0?'학습 전 기준 모델':result.round+'라운드 모델'} · 재질 ${result.material} · 표시 가능한 상자 ${result.boxes.length}개`;
      $('raw').textContent=result.raw_model_text;$('decision').textContent=result.decision+' — '+result.decision_reasons.join(' / ');
      $('coverage').textContent=[result.parse_note,result.coverage_note,result.confidence_note,result.empty_note].filter(Boolean).join(' ');
      for(const box of result.boxes){const button=document.createElement('button');button.className='box';button.textContent=`${box.id}. ${box.name}`;button.onclick=()=>showEvidence(box);$('boxes').append(button);}
      if(result.empty_defects_output){const button=document.createElement('button');button.className='box';button.textContent='결함 목록을 비워 낸 출력';button.onclick=showEmptyOutput;$('boxes').append(button);}
      $('grounding').replaceChildren();for(const message of groundingMessages(result)){const paragraph=document.createElement('p');paragraph.textContent=message;$('grounding').append(paragraph);}
      const maps=result.gradcam||[];
      const available=maps.find(map=>map.status==='generated')||maps[0];
      const availableBox=result.boxes.find(box=>box.id===available?.box_id);
      if(availableBox)showEvidence(availableBox);
      else if(result.empty_defects_output)showEmptyOutput();
      else if(result.boxes.length)showEvidence(result.boxes[0]);
      else{
        $('gradcam').textContent='유효한 예측 상자가 없고 빈 결함 목록 응답도 아니어서 설명 대상을 선택할 수 없습니다.';
        $('cam-state').textContent='이 영상에는 표시할 Grad-CAM이 없습니다.';
        draw();
      }
    }catch(error){if(request===epoch){reset();$('state').textContent=error.message;}}
  }
  async function loadItems(){
    const request=++epoch;reset();$('refresh').disabled=true;$('state').textContent='완료된 검증 결과를 확인하는 중입니다.';
    const round=$('round').value||'latest';
    items=[];refreshAvailability();
    try{
      const response=await fetcher('/api/items?round='+encodeURIComponent(round));const data=await response.json();if(request!==epoch)return;
      if(!response.ok)throw Error(data.error||'결과 목록을 읽지 못했습니다.');token=data.token;
      items=data.items;
      $('round').replaceChildren();
      for(const value of ['latest',...(data.rounds||[])]){const option=document.createElement('option');option.value=String(value);option.textContent=value==='latest'?'최신 완료 라운드':value===0?'R0 · 학습 전 기준 모델':`R${value} · 완료 모델`;$('round').append(option);}
      $('round').value=round;
      $('round-state').textContent=data.planned_rounds==null?'완료된 검증 결과만 표시합니다.':`계획 R${data.planned_rounds} · 최신 완료 ${data.latest_round==null?'없음':'R'+data.latest_round}. 열지도는 선택한 모델에 맞는 기록만 표시합니다.`;
      const old=$('image').value;$('image').replaceChildren();for(const item of items){const option=document.createElement('option');option.value=item.image_id;$('image').append(option);}
      refreshAvailability();
      if(data.items.some(item=>item.image_id===old))$('image').value=old;
      if(data.pending||!data.items.length){$('state').textContent='한 라운드의 검증이 모두 끝나면 모델 결과를 표시합니다. 진행 중인 일부 결과는 표시하지 않습니다.';return;}
      await choose();
    }catch(error){if(request===epoch)$('state').textContent=error.message;}
    finally{$('refresh').disabled=false;}
  }
  async function save(){
    if(!result||!picture||$('save').disabled)return;const current=result,request=epoch;$('save').disabled=true;
    try{
      const response=await fetcher('/api/review',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':token},body:JSON.stringify({image_id:current.image_id,model_binding:current.model_binding,action:$('action').value,note:$('note').value})});const data=await response.json();
      if(request===epoch)$('saved').textContent=response.ok?'이 모델 결과에 연결해 메모를 저장했습니다.':data.error;
    }catch(error){if(request===epoch)$('saved').textContent='메모를 저장하지 못했습니다. 로컬 서버 연결을 확인해 주세요.';}
    finally{if(request===epoch&&result===current)$('save').disabled=result.is_latest===false;}
  }
  $('image').onchange=choose;$('refresh').onclick=loadItems;$('save').onclick=save;
  $('round').onchange=loadItems;
  $('cam-example').onclick=()=>{if(readyIds.length){$('image').value=readyIds[(readyIds.indexOf($('image').value)+1)%readyIds.length];return choose();}};
  $('cam-toggle').onchange=()=>{$('cam-legend').className=$('cam-toggle').checked?'':'hidden';draw();};
  return {start:loadItems,choose,save,showEvidence,showEmptyOutput,state:()=>({result,picture,selected})};
}
if(typeof module!=='undefined'&&module.exports)module.exports={createInspectionUI,groundingMessages};
else createInspectionUI(document,window.fetch.bind(window),Image).start();
