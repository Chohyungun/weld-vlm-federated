"""Synthetic-only XAI record and asynchronous UI regression checks."""

import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from inspection.gradcam import bound_maps, digest, is_empty_prediction
from inspection.grounding import bound_record

ROOT = Path(__file__).resolve().parents[1]
TEXT = json.dumps({"defects": [{"iso_code": "100", "bbox_2d": [0, 0, 10, 10]}]})
BOX = {"id": 1, "defect_index": 0, "code": "100", "bbox": [0.0, 0.0, 10.0, 10.0]}
BINDING = {
    "protocol_sha": "protocol",
    "adapter_sha": "adapter",
    "round": 1,
    "selection_sha": "selection",
}


def cam_report(status="generated"):
    heatmap = [[0.0, 1.0], [0.5, 0.0]] if status == "generated" else [[0.0, 0.0], [0.0, 0.0]]
    record = {
        "image_id": "v1",
        "input_sha256": "image",
        "prediction_text_sha256": hashlib.sha256(TEXT.encode()).hexdigest(),
        "target": {
            "kind": "predicted_iso_code_mean_log_probability",
            "defect_index": 0,
            "iso_code": "100",
            "bbox_2d": [0, 0, 10, 10],
        },
        "status": status,
        "target_layer": "synthetic_test_layer",
        "patch_grid": [2, 2],
        "heatmap": heatmap,
        "heatmap_sha256": digest(heatmap),
    }
    report = {
        "schema": "followup-gradcam/v1",
        "method": "gradcam",
        "binding": BINDING,
        "actual_model_gradients": True,
        "expert_reviewed": False,
        "records": [record],
    }
    report["report_sha256"] = digest(report)
    return report


def validate_cam(report, **overrides):
    args = dict(
        binding=BINDING, image_id="v1", input_sha="image", generation={"text": TEXT}, boxes=[BOX]
    )
    return bound_maps(report, **(args | overrides))


def resign(report):
    report["report_sha256"] = digest({k: v for k, v in report.items() if k != "report_sha256"})


def test_gradcam_is_bound_to_model_image_response_target_and_actual_gradients():
    report = cam_report()
    result = validate_cam(report)
    assert result[0]["box_id"] == 1 and result[0]["status"] == "generated"
    for overrides in [
        {"input_sha": "wrong"},
        {"generation": {"text": TEXT + " "}},
        {"binding": BINDING | {"adapter_sha": "other"}},
        {"boxes": [BOX | {"defect_index": 1}]},
    ]:
        with pytest.raises(ValueError):
            validate_cam(report, **overrides)
    fake = copy.deepcopy(report)
    fake["actual_model_gradients"] = False
    resign(fake)
    with pytest.raises(ValueError, match="actual-gradient"):
        validate_cam(fake)
    leaked = copy.deepcopy(report)
    leaked["records"][0]["target"]["target_text"] = "SECRET GOLD"
    resign(leaked)
    assert "SECRET GOLD" not in json.dumps(validate_cam(leaked))


def test_gradcam_rejects_tampering_and_zero_is_not_generated_success():
    report = cam_report()
    report["records"][0]["heatmap"][0][1] = 0.7
    with pytest.raises(ValueError, match="checksum"):
        validate_cam(report)
    report = cam_report("no_positive_attribution")
    assert validate_cam(report)[0]["status"] == "no_positive_attribution"
    report["records"][0]["status"] = "generated"
    resign(report)
    with pytest.raises(ValueError, match="status"):
        validate_cam(report)
    report = cam_report()
    report["records"][0]["heatmap"][0][1] = float("nan")
    report["records"][0]["heatmap_sha256"] = digest(report["records"][0]["heatmap"])
    resign(report)
    with pytest.raises(ValueError, match="attribution"):
        validate_cam(report)


def test_gradcam_new_row_binding_is_checked_without_invalidating_legacy_bound_reports():
    report = cam_report()
    assert validate_cam(report, row_sha="row")
    report["records"][0]["row_sha256"] = "row"
    resign(report)
    assert validate_cam(report, row_sha="row")
    with pytest.raises(ValueError, match="source row"):
        validate_cam(report, row_sha="other")


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('{"defects":[]}', True),
        (' \n{"defects": []}\n후속 설명', True),
        ('{"defects":[{"iso_code":"100","bbox_2d":[0,0,0,0]}]}', False),
        ('{"defects":null}', False),
        ('{"defects":[],"defects":[]}', False),
        ('{"other":[]}\n{"defects":[]}', False),
        ("not JSON", False),
    ],
)
def test_empty_list_target_uses_raw_first_json_not_filtered_boxes(response, expected):
    assert is_empty_prediction(response) is expected


def test_empty_list_gradcam_has_no_invented_box_and_rejects_nonempty_raw_output():
    report = cam_report()
    record = report["records"][0]
    response = '{"defects":[]}'
    record["prediction_text_sha256"] = hashlib.sha256(response.encode()).hexdigest()
    record["target"] = {
        "kind": "predicted_empty_defects_list_mean_log_probability",
        "defect_index": None,
        "iso_code": None,
        "bbox_2d": None,
    }
    start = response.index("[]")
    record.update(
        objective_character_span=[start, start + 2],
        objective_token_offsets=[[start, start + 3]],
        objective_token_text=response[start : start + 3],
        shared_boundary_punctuation=True,
    )
    resign(report)
    result = validate_cam(report, generation={"text": response}, boxes=[])
    assert result[0]["box_id"] is None and result[0]["target"]["bbox_2d"] is None
    for invalid in ['{"defects":null}', '{"defects":[{"iso_code":"999","bbox_2d":[0,0,0,0]}]}']:
        record["prediction_text_sha256"] = hashlib.sha256(invalid.encode()).hexdigest()
        resign(report)
        with pytest.raises(ValueError, match="raw empty"):
            validate_cam(report, generation={"text": invalid}, boxes=[])
    record["prediction_text_sha256"] = hashlib.sha256(response.encode()).hexdigest()
    record["target"]["bbox_2d"] = [0, 0, 10, 10]
    resign(report)
    with pytest.raises(ValueError, match="raw empty"):
        validate_cam(report, generation={"text": response}, boxes=[])


def test_empty_list_shared_tokens_must_match_the_exact_saved_characters():
    response = '{"defects":[],"other":[]}'
    report = cam_report()
    record = report["records"][0]
    start = response.index("[]")
    record.update(
        prediction_text_sha256=hashlib.sha256(response.encode()).hexdigest(),
        target={
            "kind": "predicted_empty_defects_list_mean_log_probability",
            "defect_index": None,
            "iso_code": None,
            "bbox_2d": None,
        },
        objective_character_span=[start, start + 2],
        objective_token_offsets=[[start, start + 3]],
        objective_token_text="[],",
        shared_boundary_punctuation=True,
    )
    resign(report)
    result = validate_cam(report, generation={"text": response}, boxes=[])
    assert result[0]["objective_token_text"] == "[]," and result[0]["shared_boundary_punctuation"]
    for field, value in [
        ("objective_token_text", "other"),
        ("shared_boundary_punctuation", False),
        ("objective_character_span", [start + 1, start + 2]),
        ("objective_token_offsets", [[start + 1, start + 3]]),
    ]:
        invalid = copy.deepcopy(report)
        invalid["records"][0][field] = value
        resign(invalid)
        with pytest.raises(ValueError):
            validate_cam(invalid, generation={"text": response}, boxes=[])


def occlusion_record():
    return {
        "image_id": "v1",
        "input_sha256": "image",
        "baseline": {"image_id": "v1", "text": TEXT},
        "status": "tested",
        "checks": [
            {
                "box": BOX,
                "control_box": [90, 0, 100, 10],
                "responses": {
                    "predicted_region": {"image_id": "v1", "text": '{"defects":[]}'},
                    "control_region": {"image_id": "v1", "text": TEXT},
                },
                "retained_after_predicted_region_mask": False,
                "retained_after_control_region_mask": True,
            }
        ],
    }


def validate_occlusion(record, **overrides):
    args = dict(
        image_id="v1",
        input_sha="image",
        generation={"text": TEXT},
        boxes=[BOX],
        width=100,
        height=100,
    )
    return bound_record(record, **(args | overrides))


def test_occlusion_checks_input_baseline_and_recalculates_saved_retention():
    record = occlusion_record()
    result = validate_occlusion(record)
    assert result["checks"][0]["retained_after_control_region_mask"]
    assert "responses" not in result["checks"][0]
    for overrides in [{"input_sha": "wrong"}, {"generation": {"text": "different"}}]:
        with pytest.raises(ValueError):
            validate_occlusion(record, **overrides)
    record["checks"][0]["retained_after_predicted_region_mask"] = True
    with pytest.raises(ValueError, match="retention"):
        validate_occlusion(record)
    record = occlusion_record()
    record["checks"][0]["control_box"] = [1, 1, 11, 11]
    with pytest.raises(ValueError, match="nonoverlapping"):
        validate_occlusion(record)


def test_empty_grounding_is_explicitly_uninformative():
    record = {
        "image_id": "v1",
        "input_sha256": "image",
        "baseline": {"image_id": "v1", "text": '{"defects":[]}'},
        "checks": [],
        "status": "no_valid_predicted_boxes_not_a_pass",
    }
    result = validate_occlusion(record, boxes=[], generation={"text": '{"defects":[]}'})
    assert not result["checks"] and "통과했다는 뜻은 아닙니다" in result["note"]
    with pytest.raises(ValueError, match="Missing"):
        validate_occlusion(record, generation={"text": '{"defects":[]}'})


def test_embedded_ui_matches_source_and_dom_targets_exist():
    html = (ROOT / "inspection/index.html").read_text(encoding="utf-8")
    js = (ROOT / "inspection/viewer_ui.js").read_text(encoding="utf-8")
    assert html.split("<script>\n", 1)[1].split("\n</script>", 1)[0] == js
    ids = set(re.findall(r'id="([^"]+)"', html))
    assert set(re.findall(r"\$\('([^']+)'\)", js)) <= ids


def test_ui_request_image_races_save_binding_and_gradcam_states():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for synthetic DOM checks")
    source = r"""
const assert=require('node:assert/strict');
const {createInspectionUI,groundingMessages}=require('./inspection/viewer_ui.js');
const tick=()=>new Promise(resolve=>setImmediate(resolve));
class Element{
  constructor(tag='div'){this.tag=tag;this.children=[];this.value='';this.disabled=false;this.textContent='';this.style={};this.width=100;this.height=100;this.drawn=[];}
  replaceChildren(){this.children=[];if(this.tag==='select')this.value='';}
  append(child){this.children.push(child);if(this.tag==='select'&&!this.value)this.value=child.value;}
  getContext(){return {clearRect:()=>{this.drawn=[];},drawImage:image=>this.drawn.push(image.src),fillRect(){},strokeRect(){},fillText(){}};}
}
function setup(){
  const elements=new Map();const document={getElementById(id){if(!elements.has(id))elements.set(id,new Element(id==='image'?'select':'div'));return elements.get(id);},createElement(tag){return new Element(tag);}};
  const images=[],requests=[];class Picture{constructor(){images.push(this);this.naturalWidth=100;this.naturalHeight=100;}set src(value){this._src=value;}get src(){return this._src;}}
  const fetcher=(url,options)=>new Promise(resolve=>requests.push({url,options,resolve}));
  const ui=createInspectionUI(document,fetcher,Picture);
  return {ui,images,requests,$:id=>document.getElementById(id)};
}
function data(id){return {image_id:id,width:100,height:100,round:0,material:'ST',raw_model_text:'model '+id,model_binding:{adapter_sha:id},decision:'보류',decision_reasons:[],grounding:[],boxes:[{id:1,name:'균열',description:'표시 1',bbox:[0,0,10,10],evidence:{rule_candidates:[]}}]};}
function reply(request,value,ok=true){request.resolve({ok,json:async()=>value});}
async function loaded(s,id,custom=null){s.$('image').value=id;const promise=s.ui.choose();reply(s.requests.at(-1),custom||data(id));await tick();s.images.at(-1).onload();await promise;}
(async()=>{
  const s=setup();s.$('image').value='old';const old=s.ui.choose();reply(s.requests[0],data('old'));await tick();
  s.$('image').value='new';const newer=s.ui.choose();assert(s.$('save').disabled);await s.ui.save();assert.equal(s.requests.length,2);
  reply(s.requests[1],data('new'));await tick();s.images[1].onload();await newer;s.images[0].onload();await old;
  assert.equal(s.ui.state().result.image_id,'new');assert(s.$('view').drawn.every(src=>src.includes('id=new&round=0')));
  s.ui.showEvidence(s.ui.state().result.boxes[0]);assert(s.$('cam-toggle').disabled);assert(s.$('gradcam').textContent.includes('아직 생성하지'));
  const save=s.ui.save();assert.equal(JSON.parse(s.requests[2].options.body).image_id,'new');
  await loaded(s,'third');reply(s.requests[2],{saved:true});await save;assert(!s.$('saved').textContent.includes('저장했습니다'));
  s.$('image').value='bad';const bad=s.ui.choose();reply(s.requests.at(-1),{error:'실패'},false);await bad;assert.equal(s.ui.state().result,null);assert(s.$('save').disabled);assert.equal(s.$('view').drawn.length,0);
  const r=setup();r.$('image').value='a';const a=r.ui.choose();r.$('image').value='b';const b=r.ui.choose();reply(r.requests[1],data('b'));await tick();r.images[0].onload();await b;reply(r.requests[0],data('a'));await a;assert.equal(r.images.length,1);assert.equal(r.ui.state().result.image_id,'b');
  r.ui.state().result.gradcam=[{box_id:1,status:'no_positive_attribution'}];r.ui.showEvidence(r.ui.state().result.boxes[0]);assert(r.$('cam-toggle').disabled);assert(r.$('gradcam').textContent.includes('양의 기여'));
  r.ui.state().result.gradcam=[{box_id:1,status:'generated',patch_grid:[1,1],heatmap:[[1]]}];r.ui.showEvidence(r.ui.state().result.boxes[0]);assert(!r.$('cam-toggle').disabled);assert(!r.$('cam-toggle').checked);
  assert(groundingMessages({grounding:[{checks:[]}]}).some(message=>message.includes('통과했다는 뜻은 아닙니다')));
  const e=setup();const empty={...data('empty'),boxes:[],empty_defects_output:true,gradcam:[{box_id:null,target:{kind:'predicted_empty_defects_list_mean_log_probability'},status:'generated',patch_grid:[1,1],heatmap:[[1]],objective_token_text:'[],',shared_boundary_punctuation:true}]};
  await loaded(e,'empty',empty);assert.equal(e.$('boxes').children[0].textContent,'결함 목록을 비워 낸 출력');assert.equal(e.ui.state().selected,'empty_defects');assert(!e.$('cam-toggle').disabled);assert(!e.$('cam-toggle').checked);assert(e.$('cam-state').textContent.includes('바로 켤 수'));assert(e.$('gradcam').textContent.includes('실제로 결함이 없다는 확인은 아닙니다'));
  e.$('cam-toggle').checked=true;e.$('cam-toggle').onchange();assert.equal(e.$('cam-legend').className,'');
  assert(e.$('gradcam').textContent.includes('문장부호도 설명 대상에 포함돼'));
  await loaded(e,'invalid',{...data('invalid'),boxes:[],empty_defects_output:false});e.ui.showEmptyOutput();assert.equal(e.ui.state().selected,0);assert(e.$('cam-toggle').disabled);assert.equal(e.$('boxes').children.length,0);
  assert(e.$('cam-state').textContent.includes('표시할 Grad-CAM이 없습니다'));
  const m=setup();const multi=data('multi');multi.boxes.push({...multi.boxes[0],id:2,name:'기공'});multi.gradcam=[{box_id:2,status:'generated',patch_grid:[1,1],heatmap:[[1]]}];await loaded(m,'multi',multi);assert.equal(m.ui.state().selected,2);assert(!m.$('cam-toggle').disabled);
  const l=setup();const listing=l.ui.start();reply(l.requests[0],{token:'t',items:[{image_id:'plain',material:'ST'},{image_id:'ready',material:'AL',gradcam_ready:true}]});await tick();reply(l.requests.at(-1),data('plain'));await tick();l.images.at(-1).onload();await listing;
  assert(!l.$('cam-example').disabled);assert(l.$('image').children[1].textContent.includes('Grad-CAM 준비'));
  const jump=l.$('cam-example').onclick();reply(l.requests.at(-1),{...empty,image_id:'ready'});await tick();l.images.at(-1).onload();await jump;assert.equal(l.$('image').value,'ready');assert(!l.$('cam-toggle').disabled);
  const stale=setup();const staleList=stale.ui.start();reply(stale.requests[0],{token:'t',items:[{image_id:'changed',material:'ST',round:0,gradcam_ready:true}]});await tick();reply(stale.requests.at(-1),{...data('changed'),round:1,gradcam:[]});await tick();stale.images.at(-1).onload();await staleList;
  assert(stale.$('cam-example').disabled);assert(!stale.$('image').children[0].textContent.includes('Grad-CAM 준비'));assert(stale.$('cam-toggle').disabled);assert(stale.$('state').textContent.includes('1라운드'));
  const history=setup();history.$('round').value='0';await loaded(history,'baseline',{...empty,image_id:'baseline',is_latest:false});assert(history.$('save').disabled);assert(history.$('saved').textContent.includes('이전 라운드'));assert(history.requests[0].url.includes('round=0'));assert(history.images[0].src.includes('round=0'));
  history.$('round').value='1';history.$('image').value='baseline';const wrongRound=history.ui.choose();reply(history.requests.at(-1),{...empty,image_id:'baseline',round:0});await wrongRound;assert.equal(history.ui.state().result,null);assert(history.$('state').textContent.includes('라운드'));
  console.log('Synthetic UI races, stale saves, failures and Grad-CAM states passed');
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    completed = subprocess.run(
        [node, "-"],
        input=source,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
        capture_output=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "passed" in completed.stdout
