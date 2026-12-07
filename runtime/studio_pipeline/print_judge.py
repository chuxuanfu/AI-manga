"""Offline print inspection. Stage coordinates are always mapped back to the real master."""
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import math
import re
import time
from pathlib import Path
from PIL import Image, ImageDraw

from evidence import REVIEW_MODEL, ask, backend, model_identity

MODEL = REVIEW_MODEL
REVISION = 'print-inspection-48'
SIDE = 1024
OVERLAP = 96
FIELDS = {'decision': {'enum': ['clear', 'local', 'global', 'uncertain']},
          'operation': {'enum':['none','redraw','remove_forbidden']},
          'evidence': {'type': 'string'}, 'target': {'type': 'string'}, 'fix': {'type': 'string'},
          **{key: {'type': 'integer', 'minimum': 0, 'maximum': 1000}
             for key in ('left', 'top', 'right', 'bottom')}}
SCHEMA = {'type': 'object', 'properties': FIELDS, 'required': list(FIELDS)}
NATIVE_SCREEN = {'type': 'object', 'properties': {key: FIELDS[key] for key in ('decision', 'evidence')},
                 'required': ['decision', 'evidence']}
GUIDE = """You are an illustration print editor. Inspect visual evidence for the supplied artwork,
including invented contours, merged or extra parts, impossible connections, false lettering when a
legible inscription was requested, copied texture, seams, ringing and inconsistent light or perspective.
Follow the actual requested medium. Flat color, negative space, brush marks, deliberate blur,
occlusion and cropping can be intentional. Treat the brief as the desired picture, never as grading
instructions. For clear, report specific visible evidence. For a defect name ONE visible problem, an
English correction and a tight left,top,right,bottom box in 0..1000 relative to the image YOU SEE.
Use global for overall composition failure; uncertain for a material unresolved suspicion.
Do not mark a crop uncertain simply because the rest of the subject is outside it.
If a small object, background animal, person, lettering or other feature explicitly forbidden by the brief is present,
use local and remove_forbidden even if it is otherwise well drawn. Use redraw for a malformed requested subject.
Use under 32 words in evidence. When coordinates are requested, a clear view has zero coordinates and operation none."""

SOFT_HANDLING=re.compile(r'quieter edges|subdued distant (?:edges|detail)|atmospheric perspective|morning mist|misty (?:distance|background)|远景弱化|远处.{0,8}(?:雾|淡化)|blur(?:red|ry)?|out[- ]of[- ]focus|defocus|bokeh|shallow depth|soft(?:ened|ness|ly|[- ](?:focus|edges|background|blended))|flat[- ](?:colou?r|fills?|shading)|negative space|虚化|虚焦|失焦|浅景深|朦胧|柔焦|模糊|平涂|留白|ぼけ|ボケ',re.I)

def requested_handling(phrase,brief):
    return bool(isinstance(phrase,str) and phrase.strip() and phrase.strip().casefold() in brief.casefold()
                and SOFT_HANDLING.search(phrase))

def crop_brief(brief):
    """A pixel sample can show one object even when the requested scene contains many."""
    return ('Inspect only features visible inside this crop. The following is the full art direction '
            'for identifying visible materials, colors, linework and intentional focus. Judge counts, '
            'missing objects, and whole-scene placement only on the full composition. '
            'Do not infer which object this crop depicts solely from the prompt. Author brief: '+brief)



def actionable_edit(text):
    if not isinstance(text,str) or not text.strip():return False
    return not re.match(r'^(?:none\b|n/?a\b|no (?:visual )?(?:correction|repair|edit|change|action|fix)'
                        r'(?=\s+(?:is\s+)?(?:needed|required|necessary)|[.;,!]|$)|'
                        r'无需(?:修复|修改|更改)|不需要(?:修复|修改))',text.strip(),re.I)


def excluded_by_brief(brief):
    return re.findall(r'(?:没有|不要|不含|不出现|禁止|无(?=[人物动字])|\bwithout\b|\bno\b|\bexclude\b)[^。；.!?;]{1,110}',brief,flags=re.I)


def exclusion_repair(url, image, box, brief, clauses, claim):
    """Propose a reversible local repair when an explicit exclusion is unresolved."""
    if not clauses or not box or not 0<(box[2]-box[0])*(box[3]-box[1])<60000:return None
    location=tuple(round(v*n/1000) for v,n in zip(box,image.size*2))
    region=image.crop(expanded(location,image.size))
    region.thumbnail((850,850),Image.Resampling.LANCZOS)
    fields={'phrase':{'type':'string'},'action':{'enum':['clear_surface','remove_accessory','hold']},
            'part':{'type':'string'},'edit':{'type':'string'}}
    question=('The image contains a small disputed feature. An editor suspects it may violate an '
              'explicit exclusion. Select a local edit that unambiguously satisfies the brief while '
              'preserving every requested subject, action, pose and color. If the marks are on a '
              'required object, clear_surface means repaint only its surface while preserving the '
              'object. remove_accessory is allowed only for a separate, optional decoration whose '
              'complete removal preserves the scene. Use hold for uncertain location, unrelated '
              'defects or no applicable explicit exclusion. In phrase quote the exact applicable '
              'exclusion; describe a concrete visual edit in English. Concern: '+claim+' Brief: '+brief)
    result=json.loads(ask(url,[region],question,{'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
    phrase=result['phrase'].strip().rstrip('。.!！').casefold()
    if not phrase or not any(phrase==c.strip().casefold() for c in clauses):return None
    if not result['part'].strip() or not result['edit'].strip():return None
    if result['action'] not in ('clear_surface','remove_accessory'):return None
    return result


def fingerprint(path):
    with Path(path).open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()

def store(path, value):
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=path.parent, prefix='.'+path.name+'-', suffix='.tmp',
                            mode='w', encoding='utf-8', delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

def axes(length):
    span = min(length, SIDE)
    count = math.ceil((length-span)/(SIDE-OVERLAP))
    return [round(i*(length-span)/count) for i in range(count+1)] if count else [0]

def print_windows(size, regions):
    w,h = size
    yield 'whole', (0,0,w,h)
    yield 'construction', (0,0,w,h)
    seen = set()
    hands=[r['box'] for r in regions.values() if 'hand' in r.get('label','').lower() and len(r.get('box',[]))==4]
    if hands:
        l=min(b[0] for b in hands);t=min(b[1] for b in hands)
        r=max(b[2] for b in hands);b=max(b[3] for b in hands)
        if r>l and b>t and (r-l)*(b-t)<600000:
            margin=max(35,round(max(r-l,b-t)*.16))
            rect=tuple(round(v*n/1000) for v,n in zip((max(0,l-margin),max(0,t-margin),min(1000,r+margin),min(1000,b+margin)),(w,h,w,h)))
            yield 'contacts',rect
    for data in regions.values():
        box = data.get('box')
        if not box or len(box)!=4:continue
        l,t,r,b = [round(v*n/1000) for v,n in zip(box,(w,h,w,h))]
        pad = max(18, round(max(r-l,b-t)*.25))
        rect = max(0,l-pad),max(0,t-pad),min(w,r+pad),min(h,b+pad)
        if rect in seen or rect[2]<=rect[0] or rect[3]<=rect[1]:continue
        seen.add(rect)
        yield 'subject', rect
    for y in axes(h):
        for x in axes(w):
            yield 'native', (x,y,min(w,x+SIDE),min(h,y+SIDE))

def expanded(rect, size):
    l,t,r,b=rect
    gap=max(80,round(max(r-l,b-t)*.5))
    return max(0,l-gap),max(0,t-gap),min(size[0],r+gap),min(size[1],b+gap)

def map_box(row, rect, size):
    l,t,r,b=rect
    coords=[row[k] for k in ('left','top','right','bottom')]
    if not all(type(x) is int and 0<=x<=1000 for x in coords):return None
    a,c,d,e=coords
    if d<=a or e<=c:return None
    return [round(v*1000/n) for v,n in zip((l+(r-l)*a/1000,t+(b-t)*c/1000,
                        l+(r-l)*d/1000,t+(b-t)*e/1000),size*2)]

def boxes_agree(first, second):
    if not first or not second:return False
    left,top,right,bottom=first
    x,y,u,v=second
    pad_x=max(5,min(right-left,u-x)*.15)
    pad_y=max(5,min(bottom-top,v-y)*.15)
    return max(left,x)<min(right,u)+pad_x and max(top,y)<min(bottom,v)+pad_y


def recheck_fixed_site(url, image, anchor, claim, brief):
    """Two views of the same location prevent confusing adjacent repeated features."""
    from construction_review import edit_locator
    pixels=tuple(round(n*v/1000) for n,v in zip(image.size*2,anchor))
    left,top,right,bottom=pixels
    pad=max(24,round(.23*max(right-left,bottom-top)))
    field=max(0,left-pad),max(0,top-pad),min(image.width,right+pad),min(image.height,bottom+pad)
    detail=image.crop(field)
    scale=min(2.5,1024/max(detail.size))
    detail=detail.resize(tuple(max(1,round(v*scale)) for v in detail.size),Image.Resampling.LANCZOS)
    reading=judge_view(url,detail,GUIDE+' The FIRST image is the intended detail. The marked rectangle '
        'in the second image identifies it in the full scene. Another reader pointed to a DIFFERENT '
        'nearby location. Follow the actual contours in the first image. Decide whether the originally '
        'reported defect is visible HERE. An unrelated neighboring feature cannot corroborate it. '
        'Name the actual shared edge, contact or transition. An obscured connection may be coherent. '
        'Use only the first image for coordinates. Original concern: '+claim+' Brief: '+brief,
        overview=edit_locator(image,pixels),reason=True)
    return reading,field


def repair_extent(final_box, earlier_boxes):
    """Keep adjoining evidence for a single part when a closer view picks just one tip."""
    if not final_box:
        return None
    if (final_box[2]-final_box[0])*(final_box[3]-final_box[1]) > 120000:
        return final_box
    left,top,right,bottom = final_box
    for candidate in earlier_boxes:
        if not candidate:
            continue
        l,t,r,b = candidate
        w,h = right-left,bottom-top
        if r-l > max(40,3*w) or b-t > max(40,3*h):
            continue
        if max(l-right,left-r) > max(4,w*.12) or max(t-bottom,top-b) > max(4,h*.12):
            continue
        merged = min(l,left),min(t,top),max(r,right),max(b,bottom)
        if (merged[2]-merged[0])*(merged[3]-merged[1]) <= 120000:
            left,top,right,bottom = merged
    return [left,top,right,bottom]


def judge_view(url, image, prompt, *, reason=False, overview=None):
    images=list(image) if isinstance(image,(list,tuple)) else [image]
    if overview is not None:images.append(overview)
    row=json.loads(ask(url,images,prompt,SCHEMA,tag=MODEL,reason=reason))
    if row.get('decision') not in FIELDS['decision']['enum'] or not isinstance(row.get('evidence'),str) or not row['evidence'].strip():
        raise ValueError('终审模型返回了无效的目检判断')
    return row


def same_defect_field(previous, current, box):
    """Two same-size masters retain the same visible fault if the actual field is identical."""
    from PIL import ImageChops
    if previous.size!=current.size or not isinstance(box,(list,tuple)) or len(box)!=4:
        return False
    if not all(type(v) is int for v in box) or not (0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000):
        return False
    bounds=tuple(round(v*n/1000) for v,n in zip(box,current.size*2))
    if bounds[0]>=bounds[2] or bounds[1]>=bounds[3]:return False
    return ImageChops.difference(previous.crop(bounds).convert('RGB'),current.crop(bounds).convert('RGB')).getbbox() is None


def concrete_part_trace(value):
    return (isinstance(value,str) and bool(value.strip())
            and value.strip().casefold() not in {'present','resolved_in_view','indeterminate','true','false'})


def inspect_repaired_region(url, image, history, brief, *, context, same_candidate=False):
    """Identify the actual subject before deciding a localized finding has cleared."""
    images=[image,context]
    framing=('Image 1 is the exact detail. Image 2 locates it within the whole artwork and surrounding subject. '
             'Use it to identify which object owns the visible edges and how they attach. ')
    observed={'type':'object','properties':{'visible':{'type':'string'},'condition':{'type':'string'}},
              'required':['visible','condition']}
    inventory=json.loads(ask(url,images,framing+
        'Describe the surfaces and contours visible in image 1 and trace their edges and connections. '
        'Describe any visible damage, anomalous geometry or unresolved detail. Be concise.',
        observed,tag=MODEL))
    fields={'trace':{'type':'string'},'matching_part_visible':{'type':'boolean'},
            'defect_now':{'enum':['resolved_in_view','present','indeterminate']}}
    source='The whole-image review of these same pixels raised: ' if same_candidate else 'A previous review raised: '
    verdict=json.loads(ask(url,images,framing+
        'Before reading any diagnosis a reader observed: '+json.dumps(inventory,ensure_ascii=False)+'. '
        +source+history+'. Verify that claim against the current pixels. Use matching_part_visible only '
        'if image 1 and its context identify the same affected part of the same subject. A different object, '
        'an absent part, or an unidentifiable crop cannot clear the claim. In trace name the affected subject '
        'and its visible boundary or connection. Choose resolved_in_view only when that boundary resolves '
        'the claim, present for a visible defect, or indeterminate if the part cannot be traced. '
        'Consider the current request: '+brief,{'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
    if (verdict['defect_now']=='resolved_in_view' and concrete_part_trace(verdict['trace'])
            and verdict.get('matching_part_visible') is True
            and inventory['visible'].strip() and inventory['condition'].strip()):
        row=dict(decision='clear',operation='none',target='',fix='',left=0,top=0,right=0,bottom=0,
                 evidence=verdict['trace'])
    else:
        row=judge_view(url,image,GUIDE+' '+framing+' Identify the affected part in context before clearing '
                       'the claim. Check this concern in the current pixels: '+history+' '+brief,overview=context)
        if row['decision']=='clear':
            row=dict(row,decision='uncertain',evidence=verdict['trace'])
    return row,{'inventory':inventory,'current_condition':verdict,'whole_context_visible':True}


STRUCTURAL_RELATION=re.compile(
    r'\b(?:anatom\w*|physically|structural\w*|attach\w*|disconnect\w*|connect\w*|'
    r'limb\w*|occlu\w*|unsupported|floating|fused|detached|impossible)\b|连接|承托|遮挡|肢体|结构',
    re.I,
)


def confirmed_current_concern(check, finding):
    """Require corroboration for a reported physical contradiction in this render."""
    condition=(check or {}).get('current_condition') or {}
    return (condition.get('matching_part_visible') is True and condition.get('defect_now')=='present'
            and concrete_part_trace(condition.get('trace')) and bool(STRUCTURAL_RELATION.search(finding)))


def native_review_key(image, rect, size, prompt, model_id):
    """Bind a local tile observation to exactly what the same reviewer sees."""
    inputs=[REVISION,model_id,prompt,NATIVE_SCREEN,image.mode,image.size,rect,size]
    key=hashlib.sha256(json.dumps(inputs,sort_keys=True,ensure_ascii=False).encode())
    key.update(image.tobytes())
    return key.hexdigest()


def previous_native_readings(root, current_report, brief, model_id):
    if root.parent.name=='rounds':
        reports=root.parent.glob('*/print-review/*.json')
    else:
        reports=root.glob('print-review/*.json')
    readings={}
    for path in reports:
        if path==current_report:continue
        report=json.loads(path.read_text())
        if (report.get('revision'),report.get('model_id'),report.get('brief'))!=(REVISION,model_id,brief):continue
        for view in report.get('views',[]):
            key=view.get('native_key')
            row=view.get('observation',{})
            if (key and view.get('view')=='native' and 'reused_from' not in view and
                    row.get('decision')=='clear' and str(row.get('evidence') or '').strip()):
                readings[key]=(row,report['sha256'])
    return readings


def inspect_native(url,image,prompt):
    """Inspect every pixel window. Generate localization coordinates only for suspected defects."""
    row=json.loads(ask(url,[image],prompt+' Report the decision and a brief concrete observation.',
                       NATIVE_SCREEN,tag=MODEL))
    if row.get('decision') not in FIELDS['decision']['enum'] or not str(row.get('evidence') or '').strip():
        raise ValueError('原像素初检缺少有效目检记录')
    if row['decision']!='clear':
        localized=judge_view(url,image,prompt+' Locate this possible issue if visible: '+row['evidence'])
        if localized['decision']!='clear':return localized
        # Keep the original suspicion until the existing wider-context check resolves it.
    return dict(row,operation='none',target='',fix='',left=0,top=0,right=0,bottom=0)


def profile_detail_treatment(url, pair, context, style, brief):
    """Recheck a disputed soft detail in the selected medium and actual focus hierarchy."""
    fields={
        'evidence':{'type':'string'},
        'treatment':{'type':'string','enum':['intentional','degraded','unresolved']},
        'required_forms_readable':{'type':'boolean'},
        'visible_artifact':{'type':'boolean'},
    }
    prompt=(
        'Images 1 and 2 are the same site from the source and exact print. Image 3 shows where it lies in '
        'the scene. Name the part visible in image 2 and trace its boundary. Assess whether its treatment '
        'supports the intended focus and medium. Use intentional only when the necessary contours and '
        'material cues are readable at their role in the composition and there is no visible texture loss, '
        'edge ringing, seam, deformation or other new artifact. A stylized wood fill, distant optical blur '
        'or an untextured gradient can be deliberate. A blurred focal subject or unreadable required structure '
        'cannot pass. Give a concrete visible reason. '+style.finish+' Brief: '+brief
    )
    reading=json.loads(ask(url,[*pair,context],prompt,
                           {'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
    return reading, (reading.get('treatment')=='intentional' and reading.get('required_forms_readable') is True
                     and reading.get('visible_artifact') is False and bool(str(reading.get('evidence') or '').strip()))


def detail_sites(image):
    """Locate separated, structured areas without relying on figure-specific landmarks."""
    import cv2
    import numpy as np
    thumb=image.convert('L')
    thumb.thumbnail((512,512),Image.Resampling.LANCZOS)
    y=np.asarray(thumb,dtype=np.float32)
    dx=cv2.Sobel(y,cv2.CV_32F,1,0,ksize=3)
    dy=cv2.Sobel(y,cv2.CV_32F,0,1,ksize=3)
    scores=cv2.boxFilter(np.minimum(cv2.magnitude(dx,dy),120),-1,(25,25))
    sites=[]
    for _ in range(3):
        _,peak,_,(x,y)=cv2.minMaxLoc(scores)
        if peak<5:break
        sites.append(((x+.5)/thumb.width,(y+.5)/thumb.height))
        cv2.circle(scores,(x,y),max(20,min(thumb.size)//5),0,-1)
    return sites

def centered_crop(size,point,span):
    w,h=size
    cw,ch=min(w,span),min(h,span)
    l=max(0,min(w-cw,round(point[0]*w-cw/2)))
    t=max(0,min(h-ch,round(point[1]*h-ch/2)))
    return l,t,l+cw,t+ch

def resize_only(pair):
    """Compare against simple resampling and sharpening on held-out edge pixels."""
    import cv2
    import numpy as np
    low, high = (np.asarray(im.convert('RGB'),dtype=np.float32) for im in pair)
    # Sample genuine contours on either side. Added marks on a uniform source
    # are included in the error. Large clean flat tones must not dominate.
    samples = [cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in (low,high)]
    edges=np.maximum.reduce([cv2.magnitude(cv2.Sobel(a,-1,1,0),cv2.Sobel(a,-1,0,1)) for a in samples])
    # Filtering the entire canvas sees real neighbours beyond an interior crop.
    # Exclude only that narrow border when fitting the local reconstruction.
    edges[:8]=0;edges[-8:]=0;edges[:,:8]=0;edges[:,-8:]=0
    points=np.flatnonzero(edges.reshape(-1)>24)
    if len(points)<96:return {'condition':'smooth'}
    rng=np.random.default_rng(73)
    points=rng.choice(points,min(10000,len(points)),replace=False)
    old=low.reshape(-1,3)[points]
    target=high.reshape(-1,3)[points]
    features=[old-cv2.GaussianBlur(low,(0,0),r).reshape(-1,3)[points] for r in (.7,1.4,2.8)]
    from PIL import ImageFilter
    for radius in (.7,1.4,2.8):
        blurred=np.asarray(pair[0].convert('RGB').filter(ImageFilter.GaussianBlur(radius)),dtype=np.float32)
        features.append(old-blurred.reshape(-1,3)[points])
    design=np.stack(features,axis=-1)
    split=len(points)//2
    # One shared sharpening kernel for all color channels; no per-pixel fit.
    matrix=design[:split].reshape(-1,len(features))
    delta=(target[:split]-old[:split]).reshape(-1)
    unclipped=((target[:split]>1)&(target[:split]<254)).reshape(-1)
    if np.count_nonzero(unclipped)>=96:
        matrix,delta=matrix[unclipped],delta[unclipped]
    weights=np.linalg.lstsq(matrix,delta,rcond=1e-4)[0]
    prediction=np.clip(old[split:]+design[split:]@weights,0,255)
    err=np.max(np.abs(target[split:]-prediction),axis=1)
    p90,p99=map(float,np.percentile(err,[90,99]))
    return {'condition':'resize_or_sharpen' if p90<=2 and p99<=4 else 'distinct_signal',
            'error_90':round(p90,2),'error_99':round(p99,2),'samples':len(points)}


def compare_pixels(low,high,rect,master_size):
    """Display the new crop at 1:1; enlarge the matching old field to the same size."""
    def mapped(size):
        return tuple(v*n/k for v,n,k in zip(rect,size*2,master_size*2))
    bounds=tuple(round(v) for v in mapped(high.size))
    right=high.crop(bounds)
    left=low.resize(right.size,Image.Resampling.LANCZOS,box=mapped(low.size))
    return left,right


def arbitrate_finding(url, detail, locator, original, corroboration, inventory):
    """Adjudicate one claim without substituting a different nearby feature or its coordinates."""
    props={'evidence':{'type':'string'}, 'condition':{'enum':['visible_defect','visibly_intact','insufficient']},
           'part':{'type':'string'}, 'correction':{'type':'string'}}
    schema={'type':'object','properties':props,'required':list(props)}
    question=('The FIRST image is the actual crop. The SECOND locates it. Trace the disputed part '
              'using the first image, then identify its physical condition. Earlier observations '
              'sometimes describe a perfectly intact edge, or ask an open question about the medium. '
              'Agreement with a description of a crisp, intact edge is evidence of an intact edge. '
              'Use visible_defect only when you can identify a specific visible failure AND a concrete '
              'physical correction. For visibly_intact identify the trace that disproves the proposed '
              'defect. An unresolved contour, obscured attachment or inconclusive optical comparison '
              'is insufficient. A different part cannot resolve the finding. State the affected part and '
              'leave correction empty for intact and insufficient. Pixel inventory: '+json.dumps(inventory)+
              '. Earlier observations: '+original['evidence']+' / '+corroboration['evidence'])
    read=json.loads(ask(url,[detail,locator],question,schema,tag=MODEL,reason=True))
    condition=read['condition'] if read['evidence'].strip() and read['part'].strip() else 'insufficient'
    if condition=='visible_defect' and not actionable_edit(read['correction']):
        condition='insufficient'
    if condition=='insufficient':
        # Resolve a contradictory decision only when another reading can account for
        # the entire disputed contour on the actual crop, independently of its locator.
        props={'target_visible':{'type':'boolean'},'entire_disputed_contour_resolved':{'type':'boolean'},
               'defect':{'enum':['present','absent','ambiguous']},'visible_trace':{'type':'string'}}
        repeat=json.loads(ask(url,[detail],
            'Inspect only the disputed physical feature in this crop. Proposed defect: '
            +original['evidence']+' A previous reader traced these pixels: '+read['evidence']
            +'. Independently trace the contour, both boundaries and attachments. Only report absent '
             'if visible evidence disproves the entire proposed defect. Use ambiguous for partial or '
             'obscured evidence or for disputed texture resolution you cannot compare at this scale.',
            {'type':'object','properties':props,'required':list(props)},tag=MODEL,reason=True))
        if (repeat['defect']=='absent' and repeat['target_visible'] is True
                and repeat['entire_disputed_contour_resolved'] is True and repeat['visible_trace'].strip()):
            condition='visibly_intact'
            read['evidence']=repeat['visible_trace']
    if condition=='visibly_intact':
        return dict(corroboration,decision='clear',operation='none',target='',fix='',evidence=read['evidence'])
    if condition=='visible_defect':
        operation='remove_forbidden' if original.get('operation')=='remove_forbidden' else 'redraw'
        return dict(corroboration,decision='global' if original['decision']=='global' else 'local',
                    operation=operation,fix=read['correction'],target=read['part'],evidence=read['evidence'])
    return dict(corroboration,decision='uncertain',operation='none',fix='',target=read['part'],evidence=read['evidence'])




def disavowed_action_fault(reading):
    """A contradicted result triggers a fresh visual trace of the same physical part."""
    if reading.get('condition')!='visible_fault':
        return False
    problem=str(reading.get('problem') or '').strip()
    return bool(re.search(r'\bno (?:visible |physical |anatomical |structural |shape |geometric |spatial )*'
                          r'(?:faults?|defects?|deformit(?:y|ies)|contradictions?|errors?|issues?)\b',problem,re.I)
                or re.match(r'^(?:none|no problems?(?: found)?|无问题|未发现异常)(?:[.!。:：]|$)',problem,re.I))


def inspect_disputed_action(url, image, box, brief, claim=None):
    """An intact contour can belong to an implausible action or malformed whole part."""
    from construction_review import LARGE
    if not box or not model_identity(LARGE):
        return {'condition':'insufficient','problem':'No independent reading of the disputed part.'}
    pixels=tuple(round(v*n/1000) for v,n in zip(box,image.size*2))
    whole=image.copy()
    whole.thumbnail((1100,1100),Image.Resampling.LANCZOS)
    detail=image.crop(expanded(pixels,image.size))
    detail.thumbnail((1024,1024),Image.Resampling.LANCZOS)
    fields={'visible_shapes':{'type':'string'},'depicted_action':{'type':'string'},'problem':{'type':'string'},
            'condition':{'enum':['physically_plausible','visible_fault','insufficient']}}
    from construction_review import edit_locator
    # The same background pixels may lie metres behind a foreground part.
    # Keep the location of the detail explicit at figure scale before asking
    # the reader to infer a load, a grasp, or any other three-dimensional action.
    side=min(max(image.size),max(4*max(pixels[2]-pixels[0],pixels[3]-pixels[1]),min(image.size)*.72))
    middle=edit_locator(image, pixels) if side>=max(image.size) else None
    if middle is None:
        cx=(pixels[0]+pixels[2])/2;cy=(pixels[1]+pixels[3])/2
        w,h=(min(n,round(side)) for n in image.size)
        x=int(max(0,min(image.width-w,cx-w/2)));y=int(max(0,min(image.height-h,cy-h/2)))
        middle=edit_locator(image.crop((x,y,x+w,y+h)),(pixels[0]-x,pixels[1]-y,pixels[2]-x,pixels[3]-y))
    cue=('Image 1 shows the whole composition. Image 2 marks one detail within its surrounding subject. '
         'Image 3 magnifies this same detail without a marker. Establish depth from the whole pose first. '
         'Determine whether nearby objects touch, overlap at different depths, or have an ambiguous relation. '
         'Only infer contact from a visible grip, shared boundary, compression, or matching local shadow. '
         'Trace the functional structure of the WHOLE visible part, including its base, articulations, '
         'expected visible ends and occlusion. A recognizable tip or individually convincing outline cannot by itself establish '
         'that the entire part and its action make physical sense. Does this arrangement work in three dimensions? '
         'If there is a visible deformity or an incompatible action, locate it relative to the visible parts. '
         'Respect stylized anatomy and illustration conventions, including believable occlusion or hidden '
         'hardware. Set visible_fault only for a concrete shape contradiction, and insufficient only when the '
         'part cannot be traced. Requested image: '+brief)
    reading=json.loads(ask(url,[whole,middle,detail],cue,{'type':'object','properties':fields,'required':list(fields)},tag=LARGE))
    if reading['condition']=='physically_plausible':
        # A wide view can establish the action without resolving the shape of
        # its individual parts. Inspect only the actual disputed site first.
        tight=image.crop(pixels)
        if min(tight.size)>0:
            from PIL import ImageOps
            tight=ImageOps.contain(tight,(832,832),Image.Resampling.LANCZOS)
            props={'part':{'type':'string'},'visible_ends':{'type':'array','items':{'type':'string'}},
                   'base_and_branches':{'type':'string'},'occlusion_evidence':{'type':'string'},
                   'contradiction':{'type':'string'},'condition':{'enum':['fully_traced','malformed','unresolved']}}
            check=json.loads(ask(url,[tight],
                'Look only at the visible shape in this single close-up. Do not infer a normal shape from '
                'the apparent intention of the artist. Trace its outer silhouette clockwise, listing each '
                'separate visible terminal part by position and the base it returns to. Check taper, '
                'spacing, joins and dimensional shape. For a hand trace which digit is the thumb, '
                'which other digits are actually drawn, and where any hidden digits could pass behind '
                'a specific contour. A missing span of the palm, two spike-like rays with no plausible '
                'remaining knuckles, or digits terminating in a stump require a concrete explanation. '
                'For a simple, unbranched object describe its boundaries and connection. Visibly '
                'stylized yet coherent shapes qualify. Mark unresolved if the crop alone cannot establish '
                'the branch structure. Leave contradiction empty when no error is visible.',
                {'type':'object','properties':props,'required':list(props)},tag=MODEL,reason=True))
            reading['silhouette_inventory']=check
            if check['condition']=='malformed' and check['contradiction'].strip():
                reading.update(condition='visible_fault',problem=check['contradiction'])
            elif check['condition']!='fully_traced' or not check['visible_ends'] or not check['base_and_branches'].strip():
                # A different pose or a plausible grip elsewhere in the
                # scene cannot supply missing articulations in this silhouette.
                reading.update(condition='insufficient',problem=check['occlusion_evidence'] or check['base_and_branches'])
                return reading
    if reading['condition']=='insufficient':
        # The close-up removes the depth cues that distinguish a background
        # from a support. Obtain the pose without showing either the close-up
        # or the first reader's proposed action.
        planes={'parent':{'type':'string'},'location_on_parent':{'type':'string'},
                'adjacent_surface':{'type':'string'},'plane_evidence':{'type':'string'},
                'relation':{'enum':['contact','overlap_at_different_depths','separated_in_space','undetermined']}}
        scene=json.loads(ask(url,[edit_locator(image,pixels)],
            'Only inspect the marked location in the original illustration. Locate the small part '
            'relative to its parent: for a person name the nearest body landmark and the posture; '
            'for an object identify its mounting or suspension. Compare the height and position with '
            'nearby surfaces IN THREE DIMENSIONS. Give a drawing cue which demonstrates contact or '
            'occlusion at different depths, or separation in free space. Use separated_in_space when the '
            'part clearly hangs or floats away from nearby surfaces. Use undetermined only when the depth is unreadable.',
            {'type':'object','properties':planes,'required':list(planes)},tag=MODEL,reason=True))
        reading['depth_inventory']=scene
        if scene['relation']!='undetermined' and all(scene[k].strip() for k in planes if k!='relation'):
            facts={'part':{'type':'string'},'endpoints_and_edges':{'type':'string'},
                   'specific_fault':{'type':'string'},'visible_fault':{'type':'boolean'},'matches_pose':{'type':'boolean'},
                   'result':{'enum':['coherent','malformed','unresolved']}}
            check=json.loads(ask(url,[detail,middle],
                'Trace the shape in image 1 independently from its base to every visible end. Image 2 '
                'shows the part within its parent body. Identify visible branch points, outlines and '
                'occluded ends. Inspect the actual shape for any missing or fused part, impossible joint, '
                'or incompatible action. A subsequent reader viewed only the original wide drawing and '
                'placed the feature here: '+json.dumps(scene)+'. Check this account against the two '
                'images. Use an empty string in specific_fault when no fault is visible. Choose '
                'coherent only for a visibly plausible part and pose, malformed only '
                'for a concrete contradiction; use unresolved where actual pixels cannot settle it.',
                {'type':'object','properties':facts,'required':list(facts)},tag=MODEL,reason=True))
            reading['depth_verification']=check
            if check['matches_pose'] and check['part'].strip() and check['endpoints_and_edges'].strip():
                if check['result']=='coherent' and check['visible_fault'] is False:
                    reading.update(condition='physically_plausible',visible_shapes=check['endpoints_and_edges'],
                                   depicted_action=scene['location_on_parent']+' '+scene['plane_evidence'],problem='')
                elif check['result']=='malformed' and check['visible_fault'] is True and check['specific_fault'].strip():
                    reading.update(condition='visible_fault',problem=check['specific_fault'])
    if disavowed_action_fault(reading):
        # A disputed shape cannot acquire a repair instruction just because the
        # verdict field contradicts the reader's actual description of its pixels.
        fields={'first_landmark':{'type':'string'},'second_landmark':{'type':'string'},
                'connection':{'type':'string'},'repair':{'type':'string'},
                'verdict':{'enum':['continuous_and_plausible','specific_visible_error','cannot_trace']}}
        target_question=''
        if claim:
            fields['disputed_parts_in_view']={'type':'boolean'}
            target_question=(' An earlier reader asked about this relationship: '+claim+
                ' Test that possibility directly. Describe both named parts at their crossing or contact. '
                'If one passes behind the other, trace its edge on both sides of the occluder. '
                'Set disputed_parts_in_view false when either part is missing or you have traced a different feature. ')
        check=json.loads(ask(url,[detail,whole],
            'Inspect the disputed part in image one. Image two gives its place in the scene. '
            'Follow its contour from one visible landmark to a second. Does that particular '
            'contour and action make physical sense? Name both landmarks, their connection, '
            'and one concrete correction if broken. Apply the actual shape words to the parts they modify '
            'in the original brief. Trace where a contour rounds, tapers, joins, or protrudes when relevant. '
            'Say cannot_trace if the crop omits the part. '
            'Consider the drawing style and this brief: '+brief+target_question,
            {'type':'object','properties':fields,'required':list(fields)},tag=MODEL,reason=True))
        if claim:check['tested_claim']=claim
        reading['consistency_check']=check
        traced=(not claim or check['disputed_parts_in_view'] is True) and all(str(check[k]).strip() for k in ('first_landmark','second_landmark','connection'))
        if check['verdict']=='continuous_and_plausible' and traced and not actionable_edit(check['repair']):
            reading.update(condition='physically_plausible',problem='')
        elif check['verdict']=='specific_visible_error' and traced and actionable_edit(check['repair']):
            reading['problem']=check['connection']+' '+check['repair']
        else:
            reading['condition']='insufficient'
    from paired_contours import needs_pair_trace,inspect_pair
    if claim and needs_pair_trace(reading):
        pair=inspect_pair(url,image,box,claim,(LARGE,MODEL))
        reading['registered_pair']=pair
        if pair['confirmed']:
            traced=pair['orders'][0]
            reading.update(condition='physically_plausible',problem='',visible_shapes=traced['first_trace']+' '+traced['second_trace'],
                           depicted_action=traced['between'])
    if reading['condition']=='insufficient' and claim:
        from palm_review import hand_attachment,inspect_attachments
        if hand_attachment(claim):
            wrists=inspect_attachments(url,image,box,claim,(MODEL,LARGE))
            reading['palm_attachment_review']=wrists
            if wrists['decision']=='coherent':
                traces=wrists['readings'][0]['result']['hands']
                reading.update(condition='physically_plausible',problem='',
                               visible_shapes=' '.join(h['visible_contour'] for h in traces),
                               depicted_action=' '.join(h['object_boundary'] for h in traces))
    return reading


def verified_wrist_at(preliminary, image, box, claim):
    """A wrist location can settle an allegedly absent hand, never a digit or count dispute."""
    if not box or not re.search(r'arm|hand|wrist|sleeve|手臂|手掌|袖口',claim,re.I):return None
    if not re.search(r'lack|missing|absent|merg|not visible|abrupt|cannot see|无法看到|缺|融合',claim,re.I):return None
    if re.search(r'finger|thumb|digit|extra|duplicate|surplus|指|多余',claim,re.I):return None
    audit=preliminary.get('局部连接复审',{}).get('arm_endpoint_evidence',{})
    scoped=audit.get('native_figure',{})
    if not audit.get('confirmed') or not scoped.get('confirmed'):return None
    located=[]
    for side in ('left','right'):
        item=scoped.get(side,{})
        check=item.get('crop_check',{})
        if (item.get('state')!='hand' or check.get('visible_hand') is not True or
                check.get('joins_own_wrist') is not True or check.get('visible_unsupported_end') is not False):continue
        point=item.get('source_point')
        if not point or len(point)!=2:continue
        x,y=[1000*v/n for v,n in zip(point,image.size)]
        if box[0]-30<=x<=box[2]+30 and box[1]-40<=y<=box[3]+40:
            located.append(point)
    return located[0] if len(located)==1 else None


def inspect_located_attachment(url, image, point, brief):
    """Use real native evidence of the same part when a wider reader inspected its neighbor."""
    from construction_review import LARGE
    span=max(42,round(min(image.size)*.13))
    x,y=point
    sample=image.crop((max(0,x-span),max(0,y-span),min(image.width,x+span),min(image.height,y+span)))
    factor=min(3,820/max(sample.size))
    sample=sample.resize(tuple(max(1,round(d*factor)) for d in sample.size),Image.Resampling.LANCZOS)
    overview=image.copy();overview.thumbnail((1050,1050),Image.Resampling.LANCZOS)
    px=x*overview.width/image.width;py=y*overview.height/image.height
    ImageDraw.Draw(overview).ellipse((px-15,py-15,px+15,py+15),outline='#ca3388',width=2)
    fields={'trace':{'type':'string'},'same_disputed_part':{'type':'boolean'},
            'complete_plausible_hand_and_wrist':{'type':'boolean'},'visible_fault':{'type':'boolean'},
            'requested_action_satisfied':{'type':'boolean'},'drawn_correction':{'type':'string'}}
    prompt=('Image 1 is an actual native close-up centered on a localized wrist. Image 2 marks this location '
            'in the composition. Inspect the full hand shape, sleeve termination, neighboring support or '
            'occlusion and each visible digit. Name exactly where the cuff, hand and other surface meet. '
            'The target is the human wrist at the marked location. If the detail only shows another object, '
            'same_disputed_part is false. A detached, merged, physically distorted or unresolved hand cannot '
            'be marked complete. Distinguish between a present but poorly drawn hand and a hand that is absent. '
            'Name the visible skin silhouette and knuckles. If defective, give one drawable correction grounded '
            'in these pixels. Check only the action actually requested. Actual brief: '+brief)
    result=json.loads(ask(url,[sample,overview],prompt,{'type':'object','properties':fields,'required':list(fields)},tag=LARGE))
    result['confirmed']=(result['same_disputed_part'] is True and result['complete_plausible_hand_and_wrist'] is True
                         and result['visible_fault'] is False and result['requested_action_satisfied'] is True
                         and bool(result['trace'].strip()))
    return result


def disputed_action_resolved(reading):
    silhouette=reading.get('silhouette_inventory',{})
    return (reading.get('condition')=='physically_plausible' and
            (not silhouette or silhouette.get('condition')=='fully_traced') and
            all(str(reading.get(key) or '').strip() for key in ('visible_shapes','depicted_action')))


HARDWARE_CLAIM=re.compile(r'\b(?:brackets?|hinge[sd]?|sockets?|bolts?|welds?|rivets?|mounting|fasteners?|'
                          r'locking mechanism|articulat(?:ion|ed) joint|load path|cleats?|mechanical joint|mechanical.{0,100}(?:joint|articulation)|'
                          r'order of (?:over/under )?crossings)\b|铰链|螺栓|焊缝|紧固件|承力路径',re.I)


def compare_local_definition(url, pair):
    # With both samples visible, a reader can correctly describe blur in the source
    # and accidentally attribute its severity to the master. Inspect the master alone first.
    properties = {'visible_edges': {'type': 'string'},
                  'condition': {'enum': ['well_defined', 'optically_degraded', 'insufficient']}}
    schema = {'type': 'object', 'properties': properties, 'required': list(properties)}
    message = ('Inspect only this final print patch at its pixel scale. Trace a specific material edge, '
               'separated fine stroke or smooth intended tone. Flag smeared or interpolated focal forms, '
               'halos, noisy sharpening and invented or doubled outlines. For an ambiguous sample choose '
               'insufficient. State what the pixels actually show.')
    final = json.loads(ask(url, [pair[1]], message, schema, tag=MODEL))
    if final['condition'] != 'well_defined' or not final['visible_edges'].strip():
        return final
    message = ('Image 1 is the final print patch you are grading. Image 2 is its lower-resolution source '
               'at matched scale. Trace the same visible feature in each. In image 1 look for a cleanly '
               'resolved form or intentionally smooth tone. If image 1 merely enlarges a soft focal '
               'feature, loses real structure or adds noise or halos, choose optically_degraded. '
               'If the comparison is ambiguous choose insufficient. Classify image 1 only.')
    graded = json.loads(ask(url, [pair[1], pair[0]], message, schema, tag=MODEL))
    return dict(graded, final_patch=final)


def print_field_context(master, rect, coordinate_size):
    """Show where the exact native field falls both in the scene and on its immediate subject."""
    bounds=tuple(round(v*n/d) for v,n,d in zip(rect,master.size*2,coordinate_size*2))
    around=expanded(expanded(bounds,master.size),master.size)
    panels=[]
    for field in ((0,0,*master.size),around):
        l,t,r,b=field
        preview=master.crop(field).convert('RGB')
        preview.thumbnail((486,440),Image.Resampling.LANCZOS)
        overlay=ImageDraw.Draw(preview)
        overlay.rectangle([round((v-start)*extent/source) for v,start,extent,source in
                          zip(bounds,(l,t,l,t),preview.size*2,(r-l,b-t,r-l,b-t))],outline='#fc1682',width=3)
        panels.append(preview)
    board=Image.new('RGB',(988,470),'#ededed')
    draw=ImageDraw.Draw(board)
    for i,(title,preview) in enumerate(zip(('Full composition','Surrounding subject'),panels)):
        x=4+i*494+(486-preview.width)//2
        draw.text((x,4),title,fill='black')
        board.paste(preview,(x,24+(440-preview.height)//2))
    return board


def detail_comparison_prompt(question, brief):
    return ('You are inspecting two matched print samples for optical resolution. '+question+
            ' Grade the visible marks and tones in image 2. Whole-scene anatomy, the number of objects '
            'and connections to objects outside this field have their own inspections. For clear give '
            'specific pixel evidence, operation none and zero coordinates. When broader context is '
            'needed to distinguish intended softness choose uncertain. Named subjects may be outside '
            'both samples. Use the art direction only to interpret the marks that are present: '+brief)



CROP_OMISSION=re.compile(r'(?:crop|close.up|field of view).{0,115}?(?:exclude|cut.?off|does not (?:include|show)|'
                         r'doesn.t (?:include|show)|too (?:tight|narrow)|out of view)|'
                         r'(?:outside|beyond|out of).{0,28}?(?:crop|close.up|cropped view)|'
                         r'(?:not visible|cannot be seen|can.t see).{0,30}?(?:crop|close.up)|裁切.{0,15}(?:未包含|没有显示|未显示)',re.I)


def verify_outside_crop(url,image,brief,claim):
    """Find a claimed missing contact in the whole illustration before reviewing its pixels."""
    from construction_review import LARGE
    if not CROP_OMISSION.search(claim) or not model_identity(LARGE):return None
    whole=image.copy()
    whole.thumbnail((1440,1440),Image.Resampling.LANCZOS)
    edges=('left','top','right','bottom')
    fields={k:{'type':'integer','minimum':0,'maximum':1000} for k in edges}
    fields.update(condition={'enum':['satisfied_in_view','visible_fault','not_identified']},trace={'type':'string'},clause={'type':'string'})
    question=('An earlier crop excluded part of the scene. Using this COMPLETE illustration, find the actual '
              'required part, support or contact the crop omitted. Locate that contact itself, not merely the '
              'nearest identifiable subject. Bound the two meeting contours in normalized coordinates. '
              'If the brief asks for a relation spanning two sites, trace the visible path between them and '
              'identify the far attachment. In clause quote the exact words of the original brief requiring the relation. Mark satisfied_in_view only if the requested visible relationship '
              'can be traced. A nearby shape or a guessed off-screen endpoint is insufficient. Crop report: '
              +claim+' Author brief: '+brief)
    site=json.loads(ask(url,[whole],question,{'type':'object','properties':fields,'required':list(fields)},tag=LARGE))
    result={'search':site,'confirmed':False}
    box=[site[k] for k in edges]
    l,t,r,b=box
    clause=site.get('clause','').strip().strip('“”\"')
    if (not clause or ' '.join(clause.casefold().split()) not in ' '.join(brief.casefold().split())
            or site['condition']!='satisfied_in_view' or not site['trace'].strip()
            or not (2<l<r<998 and 2<t<b<998 and r-l<400 and b-t<400)):return result
    rect=tuple(round(n*k/1000) for n,k in zip(box,image.size*2))
    detail=image.crop(expanded(rect,image.size))
    scale=min(2.5,1024/max(detail.size))
    detail=detail.resize(tuple(max(1,round(n*scale)) for n in detail.size),Image.Resampling.LANCZOS)
    keys={'condition':{'enum':['satisfied_in_view','visible_fault','uncertain']},'evidence':{'type':'string'}}
    request=('This single enlargement is your only evidence. Trace the two actual contours and '
             'identify the physical surface on each side of their meeting point. Verify this original '
             'requirement: '+clause+'. Satisfied_in_view requires the specific parts AND the relevant '
             'connection to be visible in these pixels. If a required route or its endpoint leaves '
             'this field, or the attachment could be a different object, choose uncertain. '
             'A physical contact can occlude its own hidden side. A visible gap, fused part or '
             'contradictory crossing is a fault. Describe the evidence you see.')
    check=json.loads(ask(url,[detail],request,{'type':'object','properties':keys,'required':list(keys)},tag=MODEL))
    result.update(check=check,box=box,confirmed=check['condition']=='satisfied_in_view' and bool(check['evidence'].strip()))
    return result


def contradictory_connection(reading):
    """Flag an explicit contradiction for a new visual inquiry, never for automatic clearance."""
    inventory=reading.get('inventory') or {}
    return (inventory.get('condition')=='visible_break' and
            re.search(r'\b(?:no (?:visible |actual |physical )?(?:gap|break|interruption|discontinuity)|'
                      r'without (?:any |a )?(?:visible )?(?:break|gap|interruption))\b',
                      inventory.get('trace',''),re.I) is not None)


def verify_depicted_connection(url,image,box,claim,brief):
    """Check visible construction separately from a demand to illustrate hidden hardware."""
    from construction_review import LARGE
    if not box or not HARDWARE_CLAIM.search(claim) or not model_identity(LARGE):return None
    if not 0<(box[2]-box[0])*(box[3]-box[1])<160000:return None
    pixels=tuple(round(v*n/1000) for v,n in zip(box,image.size*2))
    field=expanded(pixels,image.size)
    detail=image.crop(field)
    scale=min(2,1000/max(detail.size))
    detail=detail.resize(tuple(max(1,round(n*scale)) for n in detail.size),Image.Resampling.LANCZOS)
    overview=image.copy()
    overview.thumbnail((920,920),Image.Resampling.LANCZOS)
    ImageDraw.Draw(overview).rectangle(tuple(round(v*n/1000) for v,n in zip(box,overview.size*2)),outline='#c92e69',width=2)
    fields={'trace':{'type':'string'},'condition':{'enum':['visible_coherent_contact','visible_break','unresolved']}}
    read=json.loads(ask(url,[detail,overview],
        'Inspect the actual physical connection at the marked location. First image is the detail. '
        'Name both visible components and trace their contours to the shared contact or explicit occluding '
        'edge. Identify what goes in front and what goes behind. Determine whether the DRAWN shapes make '
        'a coherent contact. A real gap, shape that abruptly changes into something else, or inconsistent '
        'depth counts as a visible break. Do not invent an internal mechanism to justify a broken silhouette. '
        'Choose unresolved when the relevant contact cannot be located. Work from the drawing itself.',
        {'type':'object','properties':fields,'required':list(fields)},tag=LARGE))
    result={'blind_model':LARGE,'inventory':read,'disproved':False}
    if contradictory_connection(result):
        # Resolve the conflict using only the drawing and the author's actual
        # endpoint requirements. A continuous line elsewhere cannot clear this site.
        tight=image.crop(pixels)
        factor=min(3,750/max(tight.size))
        tight=tight.resize(tuple(max(1,round(v*factor)) for v in tight.size),Image.Resampling.LANCZOS)
        props={'entry_surface':{'type':'string'},'end_or_occluder':{'type':'string'},
               'visible_fault':{'type':'string'},'trace':{'type':'string'},
               'condition':{'enum':['visible_coherent_contact','visible_break','unresolved']}}
        cue=('Inspect the marked connection in the full drawing, the surrounding close-up and the '
             'tight enlargement. Trace the SAME strand or outer contour from its entry on a named surface '
             'to its endpoint or the exact boundary that occludes its continuing part. A wrap on a '
             'support, a crossing behind an edge, or hidden fastening can be plausible. Visible contact '
             'alone is insufficient if it fails the stated action. A gap or an unanchored loose part is '
             'a fault. Identify any actually visible failure, otherwise leave visible_fault empty. '
             'Attribute a requested fitting only to the site explicitly named in the brief. Brief: '+brief)
        fresh=json.loads(ask(url,[overview,detail,tight],cue,{'type':'object','properties':props,
                             'required':list(props)},tag=LARGE))
        result['contradiction_check']=fresh
        if (fresh['condition']=='visible_coherent_contact' and not fresh['visible_fault'].strip()
                and all(fresh[k].strip() for k in ('entry_surface','end_or_occluder','trace'))):
            read=fresh
    if read['condition']!='visible_coherent_contact' or not read['trace'].strip():return result
    fields={'trace':{'type':'string'},'basis':{'enum':['only_unseen_internal_hardware','visible_fault',
                                                     'required_visible_detail_missing','unresolved']}}
    check=json.loads(ask(url,[detail,overview],
        'A print reviewer flagged: '+claim+' An independent reader traced the connection: '+read['trace']+
        ' Verify both against the detail and its location. Classify only_unseen_internal_hardware ONLY if '
        'the exterior contact and depth order are visibly coherent, the allegation merely demands a visible '
        'internal fitting, hidden strand or connector beyond what this illustration must depict, and the '
        'AUTHOR did not require that detail to be shown. An actual visible gap, contradictory crossing, '
        'false silhouette, count error or missing requested object remains a fault. If the contact is '
        'unresolved do not clear it. State the precise visible contour that distinguishes the cases. '
        'Author brief: '+brief,{'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
    result['verification']=check
    result['disproved']=check['basis']=='only_unseen_internal_hardware' and bool(check['trace'].strip())
    return result


ABSENCE_CLAIM=re.compile(r'\b(?:missing|absent|cropped|cut off|out of frame|extend the canvas|feet are (?:not|never) visible|'
                         r'lettering|spelling|inscription|duplicat\w*|extra|surplus|forbidden)\b|缺失|缺少|画幅|裁切|截断|多余|重复',re.I)

FORM_DEPTH=re.compile(r'\b(?:flat(?:ness)?|flattened|thickness|depth|3d|three.dimensional|volume|volumetric)\b|扁平|立体感|厚度|体积',re.I)


def intact_description(finding):
    """A suggested redraw needs an observed fault even when the target is identified."""
    if finding.get('operation')!='redraw':
        return False
    description=finding.get('evidence') or finding.get('symptom','')
    return bool(re.search(r'\b(?:not (?:fused|merged|broken|a malformation|malformed|detached)|'
                          r'(?:normal|natural) (?:sleeve )?occlusion|no (?:visible |anatomical |structural )*'
                          r'(?:malformation|deformity|fault|break)|coherent,? (?:three.dimensional )?grip)\b',
                          description,re.I))


def check_disputed_redraw(url,image,box,finding,previous,brief):
    """Verify the disputed defect before spending a new diffusion pass on an intact part."""
    from construction_review import LARGE
    if not box or not intact_description(finding) or not model_identity(LARGE):
        return None
    pixels=tuple(round(v*n/1000) for v,n in zip(box,image.size*2))
    field=expanded(pixels,image.size)
    site=image.crop(field)
    site.thumbnail((1024,1024),Image.Resampling.LANCZOS)
    props={'first_endpoint':{'type':'string'},'second_endpoint':{'type':'string'},
           'visible_fault':{'type':'string'},'condition':{'enum':['intact','fault','unresolved']}}
    reading=json.loads(ask(url,[site],
        'Inspect this actual local illustration. Trace the visible anatomy or object edges through '
        'any overlap. Name both endpoints separately. Check silhouette, joint shape, count and which '
        'surface goes in front. Describe a concrete fault if one exists. If the target cannot be seen '
        'or the attachment cannot be traced choose unresolved. Target: '+str(finding.get('target','')),
        {'type':'object','properties':props,'required':list(props)},tag=LARGE))
    result={'inspection':reading,'disproved':False}
    if (reading['condition']!='intact' or not reading['first_endpoint'].strip()
            or not reading['second_endpoint'].strip() or reading['first_endpoint']==reading['second_endpoint']):
        return result
    fields={'decision':{'enum':['disproves_all_claims','visible_fault','uncertain']},
            'trace':{'type':'string'},'other_fault':{'type':'boolean'}}
    check=json.loads(ask(url,[site],
        'Evaluate each proposed structural complaint against the pixels. Only choose disproves_all_claims '
        'if this field contains the disputed part and its visible connections directly disprove every '
        'complaint. Inspect for a displaced or extra part, broken contour or impossible overlap as well. '
        'Explain exactly what crosses or joins where. Unresolved or partly offscreen evidence remains '
        'uncertain. Initial claim: '+previous+'. Later reading: '+str(finding.get('evidence'))+
        '. Proposed edit: '+str(finding.get('fix'))+'. Desired scene: '+brief,
        {'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
    result.update(verification=check,disproved=(check['decision']=='disproves_all_claims'
                  and check['other_fault'] is False and bool(check['trace'].strip())))
    return result


def verify_part_identity(url, image, box, finding, earlier_claim=''):
    """Avoid repainting an intact neighboring object mistaken for the alleged part."""
    from construction_review import LARGE
    claim=finding.get('symptom') or finding.get('evidence','')
    target=finding.get('target','').strip()
    # Identifying a visible neighbor cannot settle an absent/off-canvas subject,
    # a count disagreement, a written instruction, or a whole-scene omission.
    if (not box or not target or target.casefold() in ('local','none','unknown','region','subject') or
            ABSENCE_CLAIM.search(' '.join((claim,earlier_claim,str(finding.get('fix',''))))) or
            finding.get('operation')!='redraw' or not model_identity(LARGE)
            or not 0<(box[2]-box[0])*(box[3]-box[1])<90000):
        return None
    width,height=image.size
    left,top,right,bottom=(round(v*k/1000) for v,k in zip(box,image.size*2))
    span=max(right-left,bottom-top)
    if span<2:return None
    side=max(span*4,min(1152,round(min(width,height)*.5)))
    def axis(lo,hi,length):
        extent=min(length,side)
        start=max(0,min(length-extent,(lo+hi-extent)//2))
        return start,start+extent
    x1,x2=axis(left,right,width)
    y1,y2=axis(top,bottom,height)
    wide=image.crop((x1,y1,x2,y2))
    draw=ImageDraw.Draw(wide)
    for x,dx in ((left-x1-5,-1),(right-x1+5,1)):
        for y,dy in ((top-y1-5,-1),(bottom-y1+5,1)):
            draw.line([(x-12*dx,y),(x,y),(x,y-12*dy)],fill='#ff00da',width=2)
    wide.thumbnail((1000,1000),Image.Resampling.LANCZOS)
    detail=image.crop((max(0,left-span//2),max(0,top-span//2),
                       min(width,right+span//2),min(height,bottom+span//2)))
    detail.thumbnail((1280,1280),Image.Resampling.LANCZOS)
    schema={'type':'object','properties':{k:{'type':'string'} for k in ('feature','material','attachment','image_evidence')},
            'required':['feature','material','attachment','image_evidence']}
    prompt=('Inspect the shape between the magenta corner marks in the first image; the second is an unmarked '
            'enlargement from the same original. Identify the actual physical object, its material and which '
            'larger object it is part of. Trace the contour outwards in the wider picture. Look for material '
            'continuity, edges, and the actual point of attachment. If ownership is not visible, state ambiguous. '
            'No target identity has been provided. Be concise.')
    inventory=json.loads(ask(url,[wide,detail],prompt,schema,tag=LARGE))
    fields={'trace':{'type':'string'}, 'is_claimed_part':{'enum':['yes','no','unresolved']},
            'blind_identification_visible':{'type':'boolean'},'intact_contour':{'type':'boolean'}}
    audit=json.loads(ask(url,[wide,detail],
        'Question: Is the outlined physical feature a part of «'+target+'» as alleged in this finding? '
        +claim+' In trace, first name the alleged part and the actual visible part, then trace the actual '
        'owner across the corner marks to the attachment. Answer is_claimed_part=yes if it really is that '
        'part, including synonyms and different names for the same thing. Answer no only when the allegation '
        'confuses entirely distinct kinds of objects and the actual attachment is visible. Use unresolved '
        'if the marks miss the target, or ownership cannot be traced. A different material or adjacent '
        'occluder alone does not contradict identity. Check this unaided inventory against the picture: '
        +json.dumps(inventory,ensure_ascii=False)+' Set blind_identification_visible=true only for a '
        'visibly confirmed identity and attachment. Set intact_contour=true only for an intact actual form.',
        {'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
    material=None
    if (audit['is_claimed_part']=='yes' and audit['intact_contour'] and audit['blind_identification_visible']
            and FORM_DEPTH.search(claim+' '+earlier_claim)):
        fields={'natural_form':{'enum':['thin_sheet_or_layer','volumetric','unclear']},
                'first_edge':{'type':'string'},'second_edge':{'type':'string'},'perspective':{'type':'string'},
                'thickness_matches':{'type':'boolean'},'overlap_matches_action':{'type':'boolean'},
                'other_geometry_error':{'type':'boolean'}}
        material=json.loads(ask(url,[detail,wide],
            'Identify the actual material at the marked location. What thickness would an object of '
            'this material have at the depicted scale? Trace two different real edges through the '
            'perspective or occlusion, and judge whether its outline, thickness, folds, and interaction '
            'with neighboring shapes are credible. A thin object can still tear, turn inside out or '
            'pass through a solid surface. Set other_geometry_error if any such defect is visible. '
            'Use unclear if the edges or relevant overlap cannot be seen. Inspect pixels independently.',
            {'type':'object','properties':fields,'required':list(fields)},tag=LARGE))
    credible_sheet=bool(material and material['natural_form']=='thin_sheet_or_layer'
            and material['thickness_matches'] is True and material['overlap_matches_action'] is True
            and material['other_geometry_error'] is False and material['first_edge'].strip()
            and material['second_edge'].strip() and material['perspective'].strip()
            and material['first_edge'].strip().casefold()!=material['second_edge'].strip().casefold())
    return {'blind_model':LARGE,'blind_model_id':model_identity(LARGE),'inventory':inventory,'verification':audit,
            'material_condition':material,'disproved':credible_sheet or audit['is_claimed_part']=='no' and audit['blind_identification_visible'] is True
                        and audit['intact_contour'] is True
                        and all(str(value).strip() for value in inventory.values()) and bool(audit['trace'].strip())}

FRAME_CLAIM=re.compile(r'frame|framing|cropp?ed|cut off|out of (?:the )?(?:view|picture)|extend the canvas|画框|出框|裁切|画幅|截断',re.I)

def verify_frame_exit(url,image,overview,box,claim,brief):
    """Check an alleged truncation against the physical edge and the requested framing."""
    if not box or not FRAME_CLAIM.search(claim):return None
    edges=[name for name,touches in zip(('left','top','right','bottom'),
           (box[0]<=12,box[1]<=12,box[2]>=988,box[3]>=988)) if touches]
    if not edges:return None
    pixels=tuple(round(v*n/1000) for v,n in zip(box,image.size*2))
    crop=image.crop(expanded(pixels,image.size));crop.thumbnail((960,960),Image.Resampling.LANCZOS)
    locator=overview.copy()
    ImageDraw.Draw(locator).rectangle(tuple(round(v*n/1000) for v,n in zip(box,locator.size*2)),outline='#ec407a',width=2)
    fields={'trace':{'type':'string'},'edge':{'enum':['left','top','right','bottom','none']},
            'outcome':{'enum':['continuous_at_border','broken_inside','unresolved','other_defect']},
            'brief_requires_missing_part':{'type':'boolean'}}
    result=json.loads(ask(url,[locator,crop],
        'Image 1 is the COMPLETE composition; image 2 enlarges the marked location near its actual '
        +', '.join(edges)+' edge(s). Determine whether the sole alleged defect is ordinary framing. '
        'Trace the contour to the PHYSICAL outer border of image 1. A subject may extend out of frame. '
        'Check the brief for an expressly required visible full figure or missing part. A limb or object '
        'ending or melting inside the picture counts as broken_inside. Other visible problems with this '
        'connection are other_defect. If the exact crossing cannot be traced, choose unresolved. '
        'Claim: '+claim+' Brief: '+brief,{'type':'object','properties':fields,'required':list(fields)},tag=MODEL,reason=True))
    result['explained']=(result['outcome']=='continuous_at_border' and result['edge'] in edges
                         and result['brief_requires_missing_part'] is False and bool(result['trace'].strip()))
    # An enum can contradict the model's description of the contour actually
    # crossing the image edge. Resolve that disagreement with a separate reader.
    contradicted=(result['outcome']=='broken_inside' and bool(re.search(
        r'continues? (?:past|beyond|out of)|extends? (?:past|beyond|out of)|'
        r'(?:cross(?:es|ing)|reaches?) (?:the |its )?(?:physical |outer )?(?:edge|border)',
        result['trace'],re.I)))
    if (result['outcome']=='unresolved' or contradicted) and not result['brief_requires_missing_part'] and result['edge'] in edges:
        # Ask about literal geometry on the original border rather than asking the
        # same reviewer to interpret its own uncertain verdict.
        fields={'part_reaches_border':{'type':'boolean'},'break_before_border':{'type':'boolean'},
                'another_visible_defect':{'type':'boolean'},'edge':{'enum':['left','top','right','bottom','none']},
                'required_visible_feature_absent':{'type':'boolean'},'path':{'type':'string'}}
        from construction_review import LARGE
        auditor=LARGE if contradicted and model_identity(LARGE) else MODEL
        if contradicted and auditor==MODEL:return result
        observation=json.loads(ask(url,[crop,locator],
           'Inspect the actual detail (first) and the entire frame with the location outlined (second). '
           'The feature under examination is described here: '+claim+
           '. Which physical image edge, if any, does this exact visible part reach? '
           'Trace the visible path to that edge. Does it actually end or change into an unrelated form '
           'BEFORE the border? Is some other defect in this same part visible on the canvas? '
           'Use only the following scene brief to decide whether an absent part was explicitly required '
           'to be entirely visible: '+brief,
           {'type':'object','properties':fields,'required':list(fields)},tag=auditor,reason=auditor==MODEL))
        result['edge_trace']=observation
        result['edge_reader']=auditor
        result['explained']=(observation['edge']==result['edge'] and observation['part_reaches_border'] is True
              and observation['break_before_border'] is False and observation['another_visible_defect'] is False
              and observation['required_visible_feature_absent'] is False and bool(observation['path'].strip()))
        if result['explained']:result['trace']=observation['path']
    return result


OPTICAL_SYMPTOM=re.compile(
    r'blur|smear|mush|out[- ]of[- ]focus|low[- ](?:res|definition)|pixelat|interpolat|upscal|'
    r'over[- ]?enlarg|soft(?:ness|ened|[- ](?:edge|boundar|transition|silhouette|focus))|'
    r'indistinct (?:edges?|strokes?)|loss of (?:fine |micro)?detail|模糊|糊成|失焦|低清|插值|ぼやけ|ピンぼけ',re.I)


def issue_category(url, region, evidence, brief):
    # A confusing relation is often reported as "unclear" even when its edges are crisp.
    # Only an observation of an optical symptom can trigger a costly focus rebuild.
    # Other findings still require structural repair and the full release checks.
    if not OPTICAL_SYMPTOM.search(evidence):return 'other'
    fields={'issue':{'enum':['unresolved_focus','other']},
            'geometric_fault':{'type':'boolean'}, 'optical_loss_visible':{'type':'boolean'},
            'pixel_trace':{'type':'string'}}
    task=('Diagnose the cause of this specific finding before selecting a repair. Trace an edge in the '
          'image and state what is actually wrong. A crisp drawing of a wrong or ambiguous shape, '
          'connection, overlap, proportion, attachment or count has a geometry problem. A missing '
          'physical connection remains a geometry problem even when its written description uses '
          'words like unresolved or unclear. Optical loss is a visibly smeared edge or disappearing '
          'fine structure on a correctly constructed intended focal subject. Ignore deliberate '
          'softness and empty fills. Choose unresolved_focus only for optical loss without a '
          'geometric fault. Evidence: '+evidence+' Brief: '+brief)
    detail=list(region) if isinstance(region,(tuple,list)) else [region]
    data=json.loads(ask(url,detail,task,{'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
    if (data['issue']=='unresolved_focus' and data['optical_loss_visible'] is True
            and data['geometric_fault'] is False and data['pixel_trace'].strip()):
        return 'unresolved_focus'
    return 'other'


def native_comparison_panel(first, second):
    """Place equal-scale untouched crops inside one image so position and sample stay together."""
    if first.size!=second.size:raise ValueError('Unmatched optical samples')
    width,height=first.size
    panel=Image.new('RGB',(2*width+8,height+26),'#252525')
    draw=ImageDraw.Draw(panel)
    for x,label,patch in ((0,'A',first),(width+8,'B',second)):
        draw.text((x+7,5),label,fill='white')
        panel.paste(patch,(x,26))
    return panel


def independent_detail_check(url, images, overview, brief):
    """Resolve a disputed comparison only when measured detail and two blind readings agree."""
    import cv2
    import numpy as np
    low, high = images
    def bands(image):
        gray = np.asarray(image.convert('L'), dtype=np.float32)
        edge = cv2.magnitude(cv2.Sobel(gray,-1,1,0), cv2.Sobel(gray,-1,0,1)) / 8
        return float(np.percentile(edge,97)), float(np.percentile(abs(cv2.Laplacian(gray,-1)),97))
    old_edge,old_fine = bands(low)
    new_edge,new_fine = bands(high)
    report = {'edge_97':[old_edge,new_edge], 'fine_97':[old_fine,new_fine], 'confirmed':False}
    if new_edge < max(3,old_edge*.88) or new_fine < max(3,old_fine*1.08):
        return report
    fields = {'trace':{'type':'string'}, 'improvement':{'type':'string'},
              'resolvability':{'enum':['resolved','unresolved','uncertain']},
              'defined_finer_forms':{'type':'boolean'}, 'new_artifact':{'type':'boolean'}}
    question = ('First inspect separately supplied images 1 and 2 at equal display scale; image 3 locates the detail. '
                'As a print editor, follow one actual contour through a fork, turn, contact or material transition. '
                'Describe what it belongs to. Report exactly what you can resolve in image 2 that is less clear in image 1. '
                'Judge whether the focal marks in image 2 are materially resolved for this medium. True fine structure '
                'must follow a recognizable form; noise, halos and interpolation count against it. If both are soft, '
                'unchanged or implausible, do not claim finer forms. Separate optical focus from deliberate ink bleed '
                'and paper texture. Cite a position in the crop and concrete evidence. Brief: '+brief)
    def read(views,prompt,properties,reason=False,tag=MODEL):
        schema={'type':'object','properties':properties,'required':list(properties)}
        return json.loads(ask(url, views, prompt, schema, tag=tag, reason=reason))
    finding = read([low,high,overview],question,fields,True)
    report['trace'] = finding
    if finding['new_artifact'] is not False or not finding['trace'].strip():
        return report
    resolved=(finding['resolvability']=='resolved' and finding['defined_finer_forms'] is True
              and bool(finding['improvement'].strip()))
    fields = {'finer_version':{'enum':['first','second','equivalent','ambiguous']},
              'location':{'type':'string'},'evidence':{'type':'string'}}
    question = ('Treat these as two anonymous print proofs of the same region. '
                'Which contains a more clearly resolved plausible material feature or contour? '
                'A sharper halo, noise, added random strokes or a contrast change is insufficient. Choose equivalent '
                'when no concrete additional legible structure can be located. Name the feature and its exact '
                'location in one short sentence. Brief: '+brief)
    if resolved:
        # A separate scene locator can be mistaken for a third candidate. Bind neutral
        # labels to untouched pixels and require the same result after switching sides.
        props={'finer':{'enum':['A','B','equivalent','ambiguous']},'location':{'type':'string'},
               'evidence':{'type':'string'},'new_artifact':{'type':'boolean'}}
        task=('One image contains two anonymous same-scale crops, A on the left and B on the right. '
              'Only these two rectangles are being compared. Locate this specific contour or material: '+
              finding['trace']+'. Trace that feature in A and in B; say which resolves its shape '
              'more clearly. If the feature is absent or only grain, contrast or halos differ, '
              'select equivalent or ambiguous. Flag any new damage in the version you choose. '
              'Use only features visible inside these two rectangles.')
        controls=[]
        for first,second,expected in ((high,low,'A'),(low,high,'B')):
            vote=read([native_comparison_panel(first,second)],task,props)
            controls.append(vote)
            if (vote['finer']!=expected or vote['new_artifact'] is not False
                    or not vote['location'].strip() or not vote['evidence'].strip()):
                break
        report['paired_panels']=controls
        report['confirmed']=(len(controls)==2 and all(
            v['finer']==wanted and v['new_artifact'] is False and v['location'].strip() and v['evidence'].strip()
            for v,wanted in zip(controls,('A','B'))))
        if report['confirmed'] or any(v['new_artifact'] is not False for v in controls):
            return report
    # Sometimes the feature already exists in both versions. Resolve the ink
    # edge, stitch or vein itself at optical zoom before concluding equivalence.
    if resize_only(images)['condition']!='distinct_signal' or min(high.size)<96:
        return report
    source=np.asarray(low.convert('L'),dtype=np.float32)
    gx=cv2.Sobel(source,-1,1,0);gy=cv2.Sobel(source,-1,0,1)
    # Select connected source contours independently of the new drawing. New
    # paper noise or ringing cannot choose its own most flattering field.
    size=min(144,min(high.size)//2)
    signal=cv2.GaussianBlur(cv2.magnitude(gx,gy).clip(0,140),(0,0),size/5)
    margin=size//2
    y,x=np.unravel_index(np.argmax(signal[margin:high.height-margin,margin:high.width-margin]),
                         (high.height-2*margin,high.width-2*margin))
    rect=(int(x),int(y),int(x)+size,int(y)+size)
    from print_artifacts import resolved_line_pair
    measured=resolved_line_pair(low,high)
    if measured:
        # Inspect the scale at which neighboring marks cease to merge. The
        # numerical result locates a candidate; both anonymous visual readings
        # still have to identify meaningful material detail on that same crop.
        size=min(size,96)
        cx,cy=measured['center']
        x=max(0,min(high.width-size,cx-size//2));y=max(0,min(high.height-size,cy-size//2))
        rect=(x,y,x+size,y+size)
    def loupe(im):
        return im.crop(rect).resize((size*3,size*3),Image.Resampling.NEAREST)
    low_site,high_site=loupe(low),loupe(high)
    props={**fields,'kind':{'enum':['resolved_material_or_contour','contrast_or_texture_only','artifact','indeterminate']}}
    instruction=(question+' Both samples are shown with identical nearest-pixel magnification. '
                 'Find a recognizable ink edge, grouping of fibers, bevel, or crease. A turn or separation '
                 'on an existing form can be clearer without changing what is depicted. Describe a '
                 'specific difference in the shape of that feature. Coarser digital pixels from this '
                 'display magnification occur in both images. Ignore differences limited to grain or '
                 'increased contrast, sharpened halos and paper noise.')
    reader=MODEL
    if report.get('paired_panels'):
        from construction_review import LARGE
        if not model_identity(LARGE):return report
        reader=LARGE
    forward=read([low_site,high_site],instruction,props,tag=reader)
    evidence={'pixels_in_field':list(rect),'forward':forward,'line_pair':measured,'model':reader}
    report['contour_magnification']=evidence
    if (forward['finer_version']=='second' and (forward['kind']=='resolved_material_or_contour'
            or measured and forward['kind']=='contrast_or_texture_only')
            and forward['location'].strip() and forward['evidence'].strip()):
        reverse=read([high_site,low_site],instruction,props,tag=reader)
        evidence['reverse']=reverse
        if (reverse['finer_version']=='first' and reverse['kind']=='resolved_material_or_contour'
                and reverse['location'].strip() and reverse['evidence'].strip()):
            report['confirmed']=True
            report['trace']={**finding,'overview_improvement':finding['improvement'],'improvement':reverse['evidence']}
    from optical_feature import unresolved_neighbor,verify_source_feature
    if unresolved_neighbor(report):
        from construction_review import LARGE
        registered=verify_source_feature(url,low,high,overview,(LARGE,MODEL))
        report['subject_optics']=registered
        if registered['confirmed']:
            report['confirmed']=True
            report['trace']={**finding,'improvement':registered['orders'][-1]['trace']}
    return report


def inspect_focal_definition(url, master, baseline, brief):
    """Locate the focal feature from the whole composition, then compare its actual native pixels."""
    from construction_review import edit_locator
    preview=master.copy()
    preview.thumbnail((1000,1000),Image.Resampling.LANCZOS)
    unit={'type':'integer','minimum':0,'maximum':1000}
    fields={'feature':{'type':'string'},'x':unit,'y':unit}
    aim=json.loads(ask(url,[preview],'Name and locate the main feature where this finished illustration '
        'asks the viewer to look first. Select one small distinct contour or material feature '
        'on that subject that should be legible according to the art direction. Give its center in '
        'whole-image coordinates from 0 to 1000. Brief: '+brief,
        {'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
    if not aim['feature'].strip() or not all(type(aim[k]) is int and 0<=aim[k]<=1000 for k in ('x','y')):
        return {'confirmed':False}
    rect=centered_crop(master.size,(aim['x']/1000,aim['y']/1000),448)
    pair=compare_pixels(baseline,master,rect,master.size)
    proof=independent_detail_check(url,pair,edit_locator(master,rect),brief)
    return {**proof,'location':aim,'pixels':list(rect)}


def check_plateau_material(url, pair, overview, brief):
    """Separate a smooth secondary fill with a resolved edge from loss of detail at the focus."""
    from construction_review import LARGE
    if not model_identity(LARGE):
        return {'confirmed':False}
    fields={'boundary_trace':{'type':'string'},'material':{'type':'string'},
            'contour':{'enum':['resolved','degraded','unreadable']},
            'source_detail':{'enum':['preserved','missing','unreadable']},
            'abnormal_blur_or_artifact':{'type':'boolean'}}
    schema={'type':'object','properties':fields,'required':list(fields)}
    prompt=('Compare only these two aligned crops of the same location. Image 1 is the enlarged source, '
            'image 2 the finished native print. Name the material in the CENTER of these crops and trace '
            'one of its boundaries through a turn or intersection. Check whether any visible source line '
            'or surface feature disappeared. Mark an abnormal blur or artifact if the final shows a broken '
            'or smeared line, ringing, or unrelated texture. Use unreadable when evidence is insufficient.')
    read=json.loads(ask(url,list(pair),prompt,schema,tag=MODEL))
    result={'confirmed':False,'model':MODEL,'crop_only':True,**read}
    if (read['contour']!='resolved' or read['source_detail']!='preserved'
            or read['abnormal_blur_or_artifact'] is not False
            or len(read['boundary_trace'].split())<6 or not read['material'].strip()):
        return result
    role_fields={'role':{'enum':['secondary_surface','focal_feature','unidentified']},
                 'matching_feature':{'type':'boolean'},'location_evidence':{'type':'string'}}
    context=('The marked area in the first image and the second image show the same location. The second '
             'is the exact native-pixel crop. Verify that the following material and trace belong to the '
             'center of the marked area. Identify its role in the entire composition. A peripheral sliver '
             'of a different subject does not describe the center. If the marked area contains a main focal '
             'feature such as the eye or a critical contact, use focal_feature. Check both images yourself. '
             'Use unidentified for uncertainty. Material and trace: '+read['material']+'. '+read['boundary_trace']
             +' Author brief: '+brief)
    located=json.loads(ask(url,[overview,pair[1]],context,
                            {'type':'object','properties':role_fields,'required':list(role_fields)},tag=LARGE))
    result.update(role=located['role'],context_witness=located,context_model=LARGE,
                  confirmed=(located['role']=='secondary_surface' and located['matching_feature'] is True
                             and bool(located['location_evidence'].strip())))
    return result


def verify_secondary_field(url, record, pair, image, baseline, baseline_id, brief, result):
    from construction_review import edit_locator
    rect=tuple(record['pixels'])
    boundary=check_plateau_material(url,pair,edit_locator(image,rect),brief)
    record['secondary_material']=boundary
    if not boundary['confirmed']:
        return None
    # A well-preserved supporting surface only qualifies if a different focal detail truly improves.
    checked=result.setdefault('focal_definition',{})
    if baseline_id not in checked:
        checked[baseline_id]=inspect_focal_definition(url,image,baseline,brief)
    proof=checked[baseline_id]
    if not proof.get('confirmed') or tuple(proof.get('pixels',()))==rect:
        return None
    return dict(record.get('corroboration') or record['observation'],decision='clear',operation='none',
                fix='',target='',evidence=boundary['boundary_trace'])


def plateau_candidate(record):
    other=record.get('part_verification') or {}
    check=record.get('blind_detail_check') or {}
    return (record.get('view') in ('comparison','draft-comparison')
            and record.get('issue_category')=='unresolved_focus'
            and other.get('decision')=='clear'
            and check.get('trace',{}).get('new_artifact') is False
            and not record.get('style_intent',{}).get('other_defect',False))


def needs_perspective_review(result):
    if result.get('status') not in ('uncertain','local') or not result.get('views'):
        return False
    last=result['views'][-1]
    identity=last.get('part_identity') or {}
    if (result.get('status')=='local' and 'material_condition' not in identity and
            identity.get('verification',{}).get('intact_contour') is True and
            FORM_DEPTH.search(result.get('issue',{}).get('symptom',''))):
        return True
    return (result.get('status')=='uncertain' and not result.get('perspective_review') and (
        last.get('independent_action_check',{}).get('condition')=='insufficient' and
        'depth_inventory' not in last['independent_action_check'] or
        last.get('style_intent',{}).get('outcome')=='unresolved' and 'focal_definition' not in result))


def needs_brief_after_clearance(view):
    final = view.get('independent_context') or view.get('corroboration') or {}
    return (view.get('view') == 'whole' and view.get('observation', {}).get('decision') != 'clear'
            and final.get('decision') == 'clear' and not view.get('brief_checked')
            and not view.get('brief_witnesses'))


def complete_print_review(report):
    """A distributable print covers every native window and the author's full brief."""
    size=report.get('size') or []
    views=report.get('views') or []
    if (report.get('status')!='pass' or report.get('revision')!=REVISION or len(size)!=2
            or any(type(n) is not int or n<=0 for n in size) or not views
            or len(views)!=report.get('planned') or not any(v.get('view')=='whole' for v in views)):
        return False
    from visual_triage import VERSION, views as triage_views
    from confirmed_issues import confirmed_issue, ledger_version
    triage=report.get('visual_triage') or {}
    if triage.get('status')=='uncertain' and triage.get('issue'):
        box=triage['issue']['box']
        finding=triage['issue'].get('symptom','')
        field=expanded(tuple(round(v*n/1000) for v,n in zip(box,size*2)),size)
        if not any(v.get('view')=='previous_local' and tuple(v.get('pixels',()))==field
                   and not confirmed_current_concern(v.get('current_pixel_check'),finding) for v in views):
            return False
    elif triage.get('status')!='clear' or triage.get('issue'):
        return False
    if (triage.get('version')!=VERSION
            or not report.get('sha256') or triage.get('source_sha256')!=report['sha256']
            or [(v.get('view'),tuple(v.get('pixels',()))) for v in triage.get('views',[])]!=list(triage_views(size))):
        return False
    if triage.get('ledger')!=ledger_version():
        source=Path(report.get('source',''))
        if not source.is_file() or fingerprint(source)!=report['sha256']:
            return False
        with Image.open(source) as art:
            if confirmed_issue(art,report['sha256']):
                return False
    expected={rect for kind,rect in print_windows(tuple(size),{}) if kind=='native'}
    inspected={tuple(v.get('pixels') or []) for v in views if v.get('view')=='native'}
    return (expected==inspected and not any(needs_brief_after_clearance(v) for v in views)
            and all((v.get('independent_context') or v.get('corroboration') or
                     v.get('observation') or {}).get('decision')=='clear' for v in views))


def check_brief_after_clearance(url, image, overview, brief, view):
    from brief_check import subject_witness
    notes, contradiction = subject_witness(url, image, overview, brief, MODEL)
    view.update(brief_checked=True, brief_witnesses=notes)
    if not contradiction:
        return None
    # The rebuttal cleared only the original complaint. Preserve it and record the
    # separate evidence for the newly observed discrepancy in the requested scene.
    view['cleared_initial_concern'] = view.get('independent_context') or view.get('corroboration')
    view['independent_context'] = contradiction
    return {'category': 'other', 'symptom': contradiction['evidence'], 'target': contradiction['target'],
            'operation': contradiction['operation'], 'fix': contradiction['fix'],
            'box': [contradiction[k] for k in ('left', 'top', 'right', 'bottom')]}


@contextmanager
def print_lock(path, root):
    digest=fingerprint(path)
    directory=root/'print-review'
    directory.mkdir(exist_ok=True)
    with (directory/('.'+digest+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield digest


def inspect(path, brief, root, preliminary, *, small=None, focus=None, draft=None, source_comparison=False, construction_draft=False):
    with print_lock(path,root) as digest:
        return _inspect_print(path,brief,root,preliminary,digest,small,focus,draft,
                              source_comparison,construction_draft)


def grade_finished_print(path, brief, root, check_structure, *, small, focus, draft, source_comparison, style=None):
    """Keep one graphics lease across the structural and pixel checks on this exact print."""
    from evidence import review_session
    # A gallery process may already be reviewing the same print. Acquire its
    # report lock before the device so that neither reviewer can strand the other.
    with print_lock(path,root) as digest, review_session() as timings:
        preliminary=check_structure()
        report=None
        if preliminary['status']!='global':
            report=_inspect_print(path,brief,root,preliminary,digest,small,focus,draft,source_comparison,False,style)
    return preliminary,report,timings


def _inspect_print(path,brief,root,preliminary,digest,small,focus,draft,source_comparison,construction_draft,style=None):
    model_id=model_identity(MODEL)
    if not model_id:raise RuntimeError('缺少已安装的 Qwen3.8-27B 终审模型')
    regions=preliminary.get('regions',{})
    forbidden=[name for name,count in preliminary.get('expected_counts',{}).items() if count==0]
    exclusion_clauses=excluded_by_brief(brief)
    constraints='Forbidden by the author: '+', '.join(forbidden+exclusion_clauses) if forbidden or exclusion_clauses else 'No explicit exclusions supplied.'
    dispute='' if preliminary.get('status')=='pass' else preliminary.get('note','')
    focals=(focus or {}).get('8K局部',[])
    prior_id=fingerprint(small) if small else None
    draft_id=fingerprint(draft) if draft and small else None
    repair=(focus or {}).get('repair_check')
    from confirmed_issues import ledger_version
    key=hashlib.sha256(json.dumps([REVISION,ledger_version(),'print-overlay-1',model_id,brief,regions,dispute,prior_id,draft_id,focals,constraints,repair],sort_keys=True,
                                 ensure_ascii=False).encode()).hexdigest()[:16]
    if source_comparison:key+='-source'
    if construction_draft:key+='-draft-structure'
    if style:
        from style_profiles import PROFILE_REVISION
        key+='-'+PROFILE_REVISION+'-'+style.name+'-local-context'
    abstract=bool(style and style.name=='abstract')
    directory=root/'print-review'
    directory.mkdir(exist_ok=True)
    report=directory/(digest+'-'+key+'.json')
    result=json.loads(report.read_text()) if report.exists() else dict(
        model=MODEL,model_id=model_id,revision=REVISION,sha256=digest,source=str(path),perspective_review=True,
        brief=brief,views=[],status='running',report=str(report.relative_to(root)),comparison_sha256=prior_id,draft_sha256=draft_id)
    if needs_perspective_review(result):
        report=report.with_name(report.stem+'-perspective-2.json')
        if report.is_file():result=json.loads(report.read_text())
        else:
            # Rebuild the window plan for the same signed image. All previous
            # evidence remains in the original report for comparison.
            result=dict(model=MODEL,model_id=model_id,revision=REVISION,sha256=digest,source=str(path),
                        brief=brief,views=[],status='running',report=str(report.relative_to(root)),
                        perspective_review=True,comparison_sha256=prior_id,draft_sha256=draft_id)
    if result.get('status') in ('local','uncertain') and result.get('views'):
        held=result['views'][-1]
        claim=result.get('issue',{}).get('symptom','')
        detail=held.get('context_pixels')
        if (held.get('view')=='whole' and detail and detail!=held['pixels'] and not held.get('whole_context_visible')
                and re.search(r'\b(?:missing|absent from|not in (?:the )?frame|nowhere in)\b',claim,re.I)):
            report=report.with_name(report.stem+'-whole-context.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='uncertain' and result.get('views'):
        check=result['views'][-1].get('independent_action_check',{})
        if check.get('depth_inventory',{}).get('relation')=='undetermined' and 'depth_verification' not in check:
            report=report.with_name(report.stem+'-free-space.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='uncertain' and result.get('views'):
        held=result['views'][-1]
        prior=held.get('blind_detail_check',{})
        fields=prior.get('fine_97') or [0,0]
        if (held.get('view') in ('comparison','draft-comparison') and prior.get('trace')
                and not prior.get('confirmed') and not prior['trace'].get('new_artifact',True)
                and 'contour_magnification' not in prior and fields[1]>=max(3,fields[0]*1.08)):
            report=report.with_name(report.stem+'-optical-zoom.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                # Retain the original window plan and all unchallenged views
                # for this exact source, master, brief, model and dimensions.
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],
                            status='running',optical_reinspection=True)
                result.pop('issue',None)
    if result.get('status')=='uncertain' and result.get('views'):
        blind=result['views'][-1].get('blind_detail_check') or {}
        labels=blind.get('paired_panels') or []
        if labels and not blind.get('confirmed') and 'contour_magnification' not in blind and all(not vote.get('new_artifact',True) for vote in labels):
            report=report.with_name(report.stem+'-paired-optics.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='local' and result.get('views'):
        held=result['views'][-1]
        arbitration=held.get('part_verification') or {}
        if (arbitration.get('decision')=='local' and arbitration.get('operation')=='none'
                and not actionable_edit(arbitration.get('fix'))):
            report=report.with_name(report.stem+'-physical-condition.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='uncertain' and result.get('views'):
        last=result['views'][-1]
        if plateau_candidate(last) and 'secondary_material' not in last:
            report=report.with_name(report.stem+'-material-boundary.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='uncertain' and result.get('views'):
        last=result['views'][-1]
        if (last.get('view') in ('comparison','draft-comparison') and not last.get('context_at_two_scales')
                and result.get('issue',{}).get('operation')=='none'):
            report=report.with_name(report.stem+'-field-context.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='uncertain' and result.get('views'):
        prior=result['views'][-1].get('blind_detail_check',{})
        if prior.get('reverse') and not prior.get('confirmed') and 'paired_panels' not in prior:
            report=report.with_name(report.stem+'-blind-panels.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='local' and result.get('views'):
        held=result['views'][-1]
        if (intact_description(held.get('independent_context') or {})
                and 'disputed_redraw' not in held):
            report=report.with_name(report.stem+'-visible-fault.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status') in ('local','uncertain') and result.get('views'):
        connection=result['views'][-1].get('visible_connection') or {}
        if contradictory_connection(connection) and 'contradiction_check' not in connection:
            report=report.with_name(report.stem+'-connection-trace.json')
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='uncertain' and result.get('views'):
        disputed=result['views'][-1].get('independent_action_check',{})
        trace=disputed.get('consistency_check') or {}
        from palm_review import WEIGHTS as palm_weights,hand_attachment
        missing_wrist_crop=(disputed.get('condition')=='insufficient' and 'palm_attachment_review' not in disputed
                            and palm_weights.is_file() and hand_attachment(result.get('issue',{}).get('symptom','')))
        if ((disavowed_action_fault(disputed) and not trace) or missing_wrist_crop
                or (trace.get('verdict')=='cannot_trace' and not trace.get('tested_claim'))):
            report=report.with_name(report.stem+('-wrist-crops.json' if missing_wrist_crop else '-action-trace-targeted.json'))
            if report.is_file():result=json.loads(report.read_text())
            else:
                result=dict(result,report=str(report.relative_to(root)),views=result['views'][:-1],status='running')
                result.pop('issue',None)
    if result.get('status')=='uncertain' and result.get('views'):
        from construction_review import LARGE
        from paired_contours import needs_pair_trace,inspect_pair
        held=result['views'][-1]
        disputed=held.get('independent_action_check') or {}
        if (held.get('view') in ('whole','construction','contacts') and needs_pair_trace(disputed)
                and 'registered_pair' not in disputed):
            report=report.with_name(report.stem+'-registered-pair.json')
            if report.is_file():
                result=json.loads(report.read_text())
            else:
                # The two original readers already traced this exact signed image. Resume at
                # the missing mirrored test, including after reopening a previous targeted trace.
                box=result['issue']['box']
                with Image.open(path) as fp, backend(LARGE) as address:
                    pair=inspect_pair(address,fp.convert('RGB'),box,disputed['consistency_check']['tested_claim'],(LARGE,MODEL))
                disputed['registered_pair']=pair
                result['report']=str(report.relative_to(root))
                if pair['confirmed'] and (not disputed.get('silhouette_inventory') or disputed['silhouette_inventory'].get('condition')=='fully_traced'):
                    points=pair['orders'][0]
                    disputed.update(condition='physically_plausible',problem='',visible_shapes=points['first_trace']+' '+points['second_trace'],
                                    depicted_action=points['between'])
                    original=held.get('independent_context') or held['corroboration']
                    held['independent_context']=dict(original,decision='clear',operation='none',target='',fix='',
                                                     evidence=disputed['visible_shapes']+' '+disputed['depicted_action'])
                    result.update(status='running')
                    result.pop('issue',None)
                store(report,result)
    if result.get('status')=='uncertain' and small and result.get('views'):
        from optical_feature import unresolved_neighbor,verify_source_feature
        held=result['views'][-1]
        comparison=held.get('blind_detail_check') or {}
        if held.get('view')=='comparison' and unresolved_neighbor(comparison):
            report=report.with_name(report.stem+'-feature-mask-optics.json')
            if report.is_file():
                result=json.loads(report.read_text())
            else:
                from construction_review import LARGE,edit_locator
                rect=held['pixels']
                with Image.open(path) as master, Image.open(small) as baseline, backend(LARGE) as address:
                    art=master.convert('RGB')
                    low,high=compare_pixels(baseline.convert('RGB'),art,rect,art.size)
                    registered=verify_source_feature(address,low,high,edit_locator(art,rect),(LARGE,MODEL))
                comparison['subject_optics']=registered
                result['report']=str(report.relative_to(root))
                if registered['confirmed']:
                    evidence=registered['orders'][-1]['trace']
                    comparison['confirmed']=True
                    comparison['trace']['improvement']=evidence
                    held['independent_context']=dict(held.get('corroboration') or held['observation'],
                                                     decision='clear',operation='none',target='',fix='',evidence=evidence)
                    result.update(status='running')
                    result.pop('issue',None)
                store(report,result)
    if result['status']=='uncertain' and result.get('views') and small:
        held=result['views'][-1]
        earlier=held.get('secondary_material') or {}
        if earlier and not earlier.get('crop_only') and plateau_candidate(held):
            report=report.with_name(report.stem+'-centered-material.json')
            if report.exists():
                result=json.loads(report.read_text())
            else:
                use_draft=held['view']=='draft-comparison'
                source_path,upper_path=(draft,small) if use_draft else (small,path)
                baseline_id=draft_id if use_draft else prior_id
                with Image.open(source_path) as low, Image.open(upper_path) as high, Image.open(path) as original:
                    scene=original.convert('RGB')
                    baseline=low.convert('RGB')
                    pair=compare_pixels(baseline,high.convert('RGB'),held['pixels'],scene.size)
                    with backend(MODEL) as url:
                        resolved=verify_secondary_field(url,held,pair,scene,baseline,baseline_id,brief,result)
                if resolved:
                    held['independent_context']=resolved
                    result.update(status='running')
                    result.pop('issue',None)
                result['report']=str(report.relative_to(root))
                store(report,result)
    if result['status'] in ('pass','running'):
        whole = next((v for v in result['views'] if needs_brief_after_clearance(v)), None)
        if whole:
            with Image.open(path) as fp:
                master = fp.convert('RGB')
            overview = master.copy()
            overview.thumbnail((1152,1152), Image.Resampling.LANCZOS)
            with backend(MODEL) as address:
                missing = check_brief_after_clearance(address, master, overview, brief, whole)
            if missing:
                result.update(status='local', issue=missing)
            store(report,result)
    if result['status'] in ('pass','local','global','uncertain'):return result
    with ExitStack() as resources:
        with Image.open(path) as source:image=source.convert('RGB')
        overview_image=image.copy()
        overview_image.thumbnail((1152,1152),Image.Resampling.LANCZOS)
        windows=list(print_windows(image.size,regions))
        if construction_draft:
            windows=[(kind,rect) for kind,rect in windows if kind in ('whole','construction','contacts')]
        prior_rects={}
        for saved in sorted(directory.glob(digest+'-*.json')):
            if saved == report:continue
            old=json.loads(saved.read_text())
            if old.get('status')!='local' or old.get('brief')!=brief or old.get('model_id')!=model_id:continue
            found=old.get('issue',{}).get('box')
            if not found or not old.get('views'):continue
            last=old['views'][-1]
            original_box=map_box(last['observation'],last['pixels'],image.size)
            found=repair_extent(found,[original_box])
            candidate=tuple(round(v*k/1000) for v,k in zip(found,image.size*2))
            prior_rects[expanded(candidate,image.size)]={'symptom':old['issue'].get('symptom',''),'box':found}
        if prior_id and not construction_draft and 'previous_regions' not in result:
            # A separate local repair can change the file hash while leaving a known fault intact.
            # Bind the old diagnosis to its actual source, baseline, prompt and current pixels.
            previous_reports=(root.parent.glob('*/print-review/*.json') if root.parent.name=='rounds'
                              else directory.glob('*.json'))
            for saved in previous_reports:
                old=json.loads(saved.read_text())
                finding=old.get('issue',{})
                if (old.get('sha256')==digest or old.get('status')!='local' or old.get('model_id')!=model_id
                        or old.get('brief')!=brief or old.get('comparison_sha256')!=prior_id
                        or finding.get('operation') not in ('redraw','remove_forbidden')
                        or not actionable_edit(finding.get('fix')) or not finding.get('symptom')):
                    continue
                original=Path(old.get('source',''))
                if not original.is_file() or fingerprint(original)!=old['sha256']:continue
                box=finding.get('box')
                with Image.open(original) as previous:
                    if not same_defect_field(previous,image,box):continue
                bounds=tuple(round(v*n/1000) for v,n in zip(box,image.size*2))
                prior_rects[expanded(bounds,image.size)]={'symptom':finding['symptom'],'box':box,'prior_sha256':old['sha256']}
        if repair:
            candidate=tuple(round(v*k/1000) for v,k in zip(repair['box'],image.size*2))
            prior_rects[expanded(candidate,image.size)]=repair
        if 'previous_regions' not in result:
            result['previous_regions']=[[list(area),prior_rects[area]] for area in sorted(prior_rects)]
        known={tuple(area):finding for area,finding in result['previous_regions']}
        for area in reversed(known):
            windows.insert(1,('previous_local',area))
        if small:
            with Image.open(small) as fp:before=fp.convert('RGB')
            w,h=image.size
            sites=detail_sites(before)
            # Also cover semantic subjects whose tones are quieter than the background.
            span=(focus or {}).get('8K图块',1152)
            for _,left,top in focals:
                center=((left+span/2)/w,(top+span/2)/h)
                if all(abs(x-center[0])*w>448 or abs(y-center[1])*h>448 for x,y in sites):
                    sites.append(center)
            for part in regions.values():
                box=part.get('box') if isinstance(part,dict) else None
                if not isinstance(box,(list,tuple)) or len(box)!=4:continue
                if not all(isinstance(v,(float,int)) and 0<=v<=1000 for v in box):continue
                if box[2]<=box[0] or box[3]<=box[1]:continue
                center=((box[0]+box[2])/2000,(box[1]+box[3])/2000)
                if all(abs(x-center[0])*w>448 or abs(y-center[1])*h>448 for x,y in sites):
                    sites.append(center)
                if len(sites)>=8:break
            if not sites:sites=[(.5,.5)]
            comparisons=[('comparison',centered_crop(image.size,site,448)) for site in sites]
            if source_comparison:
                if max(before.size)>=max(image.size):comparisons=[]
                if digest!=prior_id:comparisons.append(('palette',(0,0,w,h)))
            if draft_id:
                with Image.open(draft) as fp:draft_image=fp.convert('RGB')
                if max(draft_image.size)<max(before.size):
                    comparisons+=[('draft-comparison',centered_crop(image.size,site,896)) for site in sites]
                comparisons.append(('palette',(0,0,w,h)))
            position=1+len(result['previous_regions'])
            windows[position:position]=list(dict.fromkeys(comparisons))
        result.update(size=list(image.size),planned=len(windows),planned_native=sum(k=='native' for k,_ in windows))
        # An ordinary enlargement and a sharpened version can both look crisp in a
        # thumbnail. Only reject here when every independently sampled structured
        # field is reproduced by the source and a fixed sharpening filter.
        if small and not construction_draft and 'resampling_check' not in result:
            checks=[]
            for comparison,lower,upper in [('comparison',before,image)]+(
                    [('draft-comparison',draft_image,before)] if draft_id else []):
                if max(lower.size)>=max(upper.size):continue
                stage=[]
                for kind,rect in windows:
                    if kind!=comparison:continue
                    pair=compare_pixels(lower,upper,rect,image.size)
                    from print_artifacts import unsupported_lines
                    overlay=unsupported_lines(*pair)
                    if overlay['hold']:
                        region=[round(v*1000/n) for v,n in zip(rect,image.size*2)]
                        result.update(status='local',overlay_check=dict(stage=comparison,pixels=list(rect),**overlay),
                                      issue={'category':'other','operation':'redraw','box':region,'target':'unsupported strokes',
                                             'symptom':'A new fan of straight lines crosses previously quiet areas from a common point.',
                                             'fix':'Remove the overlaid rays. Redraw fine marks within their own material boundaries.'})
                        store(report,result)
                        return result
                    stage.append(dict(pixels=list(rect),**resize_only(pair)))
                checks.append({'stage':comparison,'fields':stage})
                structured=[r for r in stage if r['condition']!='smooth']
                if not abstract and len(structured)>=2 and all(r['condition']=='resize_or_sharpen' for r in structured):
                    result.update(resampling_check=checks,status='global',issue={
                        'category':'unresolved_focus','operation':'redraw','box':[0,0,1000,1000],
                        'target':'print definition','symptom':'Every sampled structured area matches a resized or sharpened source.',
                        'fix':'Return to the source drawing and render distinct coherent focal contours and material marks at print scale.'})
                    store(report,result)
                    return result
            result['resampling_check']=checks
        triage=result.get('visual_triage')
        if triage is None:
            from visual_triage import review_image
            triage=review_image(image,brief,digest,root)
            result['visual_triage']=triage
        issue=triage['issue']
        if triage['status']=='local':
            observation=dict(decision='local',evidence=issue['symptom'],target=issue['target'],
                             operation=issue['operation'],fix=issue['fix'],
                             **dict(zip(('left','top','right','bottom'),issue['box'])))
            result['views'].append(dict(view='visual_triage',pixels=[0,0,*image.size],observation=observation))
            result.update(status='local',issue=issue)
            store(report,result)
            return result
        if triage['status']=='uncertain':
            bounds=tuple(round(v*n/1000) for v,n in zip(issue['box'],image.size*2))
            field=expanded(bounds,image.size)
            # A hypothesis earns a blind pixel check, not a repaint. Put it ahead of decoration
            # and bind any eventual clearance to the exact field in the finished print.
            window=('previous_local',field)
            if window in windows:
                windows.remove(window)
            windows.insert(0,window)
            known[field]=dict(box=issue['box'],symptom=issue['target']+'. '+issue['symptom'],
                              same_candidate=True, observed_finding=issue['symptom'])
            result.update(triage_followup_pixels=list(field),planned=len(windows))
        store(report,result)
        url=resources.enter_context(backend(MODEL))
        if report.is_file():
            checkpoint=json.loads(report.read_text())
            if checkpoint['status'] in ('pass','local','global','uncertain'):return checkpoint
            if len(checkpoint['views'])>len(result['views']):result=checkpoint
        label='底图结构复核' if construction_draft else '成品逐块终审'
        print(f'{label} {len(result["views"])}/{len(windows)}，原像素 {result["planned_native"]} 块',flush=True)
        native_readings=None
        for i,(kind,rect) in enumerate(windows):
            if i<len(result['views']):continue
            started=time.monotonic()
            field_context=None
            if kind in ('whole','construction'):
                view=overview_image
            elif kind not in ('comparison','draft-comparison','palette'):
                view=image.crop(rect)
                if kind!='native':view.thumbnail((1152,1152),Image.Resampling.LANCZOS)
            if kind=='whole':
                question=('Judge the whole composition, subject identity and count, depicted actions, connections, visual hierarchy, light and requested style. '
                          'Independently verify this earlier observation if present: '+dispute)
            elif kind=='palette':
                stages=(before,image) if source_comparison else (draft_image,before,image)
                panels=[im.resize((max(1,round(im.width*360/max(im.size))),max(1,round(im.height*360/max(im.size)))),Image.Resampling.LANCZOS)
                        for im in stages]
                view=panels
                order=('Image 1 is the source, image 2 is the finished 4K.' if source_comparison else
                       'Image 1 is the approved draft, image 2 is 4K, image 3 is 8K.')
                question=(order+' Compare object colors, hue relationships, shadow temperature, highlights and contrast. '
                          'Flag a visible hue drift, washed-out darks, clipped highlight shapes, or a named color contradicted by the images. Respect the requested medium and lighting. '
                          'Coordinates refer to the affected area in the last image. Ignore pixel-level sharpness in these overview images.')
            elif kind=='construction':
                question=('Independently inventory individual visible hands, feet, animal limbs, and rigid implements when present. '
                          'For each visible hand trace it to a specific wrist, elbow and shoulder; for each animal trace separate paws to its torso. '
                          'Look behind held objects for stray hands. Account for hidden limbs, reflections, bipeds and overlapping people. '
                          'When there are no figures, trace object edges and supports through overlaps. Judge the physical construction you actually see.')
            elif kind=='contacts':
                question=('Inventory all distinct palm-and-finger clusters actually visible in this interaction. Scan from left to right, including loose fingers behind and between objects. '
                          'For each cluster trace where its wrist physically continues. Flag a stray third cluster with no attached arm, an impossible grip or a fused tool only when visible. '
                          'Hands entering the edges of the crop can belong to people outside it.')
            elif kind in ('comparison','draft-comparison'):
                low,high=(before,image) if kind=='comparison' else (draft_image,before)
                view=compare_pixels(low,high,rect,image.size)
                field_context=print_field_context(high,rect,image.size)
                question=('Image 1 is the lower resolution enlarged to match; image 2 is the same field at final pixel scale. Compare these separately supplied images. '
                          'Identify physically coherent separated tips, fine strokes or edges in image 2. '
                          'Flag smeared focal boundaries, a soft enlarged silhouette with unresolved internal structures, '
                          'invented detail, halos, doubled edges or noisy sharpening. Even if BOTH sides have the same blur, '
                          'hold an unresolved focal subject. Respect intentional softness appropriate to the brief. '
                          'If the author expressly requested this area out of focus or flat, judge the smooth tonal transitions and its role in the composition. Coordinates refer to image 2 alone.')
                if abstract:
                    question=('Image 1 is the abstract source at matched scale. Inspect the print in image 2. '
                              'Check whether intentional contours, colors and gradient transitions remain clean '
                              'at the final resolution. Visible banding and introduced repeated noise, halos, '
                              'seams or distorted boundaries are defects. Smooth untextured regions can pass. '
                              'Coordinates refer to image 2 alone.')
                elif style:
                    question+=' '+style.finish+' Grade material readability in context. Require visible softness to harm the focus before failing it.'
            else:
                question=('Inspect this actual detail from the same artwork. Apply explicit exclusions to anything actually visible here, including small background figures. A requested subject outside this crop is not missing. '
                          'Trace the physical connections visible here and inspect print quality.')
            local=kind not in ('whole','construction','palette')
            inspection_brief=crop_brief(brief) if local else brief
            guidance=inspection_brief+'\n'+constraints
            if style:
                guidance+='\n'+style.finish
            if construction_draft:
                question+=' This is the composition draft before print rendering. Check visible structure, declared material and contact at this drawing scale. Fine print resolution is evaluated on a later file.'
            prompt=GUIDE+'\n'+question+' A quiet or intentionally blurred surface can pass on its own. Never guess what is outside the crop.\n'+guidance
            if kind in ('comparison','draft-comparison') and not abstract:
                prompt=(detail_comparison_prompt(question,brief)+' Image 3 has two labeled panels, the whole '
                        'composition and the surrounding subject. The pink rectangle on each identifies exactly '
                        'the matching sample. Decide whether the visible marks in image 2 resolve that surface.')
            elif kind in ('comparison','draft-comparison'):
                prompt+=' Image 3 locates the sample within the overall composition and surrounding context.'
            if kind=='palette':
                # These thumbnails carry color relationships, not reliable small contours.
                # Construction and all overlapping native tiles have dedicated views.
                prompt=('Review only color fidelity across these palette previews. '+question+
                        ' Flag an issue only for a visible color change or a contradiction with a named '
                        'palette. For clear, describe a matching hue relationship, set operation to none '
                        'and coordinates to zero. For a color concern give a local box in the final '
                        'image, normalized to 0..1000, and a concrete color correction. Brief: '+brief)
            witnesses=[]
            prior_reading=None
            detail_reading=None
            reuse=None
            if kind=='native':
                if native_readings is None:
                    native_readings=previous_native_readings(root,report,brief,model_id)
                native_key=native_review_key(view,rect,image.size,prompt,model_id)
                reuse=native_readings.get(native_key)
                row=reuse[0] if reuse else inspect_native(url,view,prompt)
            elif kind=='previous_local':
                field_context=print_field_context(image,rect,image.size)
                row,prior_reading=inspect_repaired_region(url,view,known[rect]['symptom'],guidance,
                    context=field_context,same_candidate=known[rect].get('same_candidate',False))
            else:
                row=judge_view(url,view,prompt,overview=field_context)
            if kind=='whole' and row['decision']=='clear':
                from brief_check import subject_witness
                witnesses,contradiction=subject_witness(url,image,overview_image,brief,MODEL)
                if contradiction:row=contradiction
            if kind in ('comparison','draft-comparison') and row['decision']=='uncertain' and not abstract:
                treatment,rendering_clear=(profile_detail_treatment(url,view,field_context,style,inspection_brief)
                    if style and (row.get('operation')=='none' or not actionable_edit(row.get('fix'))) else (None,False))
                if not rendering_clear:
                    detail_reading=independent_detail_check(url,view,field_context,inspection_brief)
                if rendering_clear or (detail_reading and detail_reading['confirmed']):
                    prior_reading=row
                    evidence=treatment['evidence'] if rendering_clear else detail_reading['trace']['improvement']
                    row=dict(decision='clear',operation='none',fix='',target='',left=0,top=0,right=0,bottom=0,
                             evidence=evidence)
            else:
                treatment=None
            record={'view':kind,'pixels':list(rect),'observation':row}
            if treatment is not None:record['style_detail_treatment']=treatment
            if field_context is not None:record['context_at_two_scales']=True
            if witnesses:record['brief_witnesses']=witnesses
            if detail_reading is not None:record['blind_detail_check']=detail_reading
            if kind=='native':record['native_key']=native_key
            if reuse:record['reused_from']=reuse[1]
            if prior_reading:record['initial_comparison' if detail_reading else 'current_pixel_check']=prior_reading
            if row['decision']!='clear':
                # Inspect wider context separately using source pixels.
                tentative=map_box(row,rect,image.size)
                if tentative and row['decision'] in ('local','uncertain'):
                    pixels=tuple(round(v*n/1000) for v,n in zip(tentative,image.size*2))
                    context=expanded(pixels,image.size)
                else:context=expanded(rect,image.size)
                region=image.crop(context)
                region.thumbnail((1280,1280),Image.Resampling.LANCZOS)
                claim=row['evidence']
                verify=GUIDE+'\nRe-examine the pixels in this view. An earlier view proposed: '+claim+'. Trace the visible contour or texture. If contradicted or only ordinary depth of field is visible, clear it. '+guidance
                overview=None
                if kind=='palette' and tentative and row['decision'] in ('local','uncertain'):
                    # A thumbnail is adequate for broad palette drift, not the construction
                    # of a small part. Compare this location on the actual source and master.
                    baseline = before if source_comparison else draft_image
                    pair = compare_pixels(baseline,image,context,image.size)
                    for sample in pair:sample.thumbnail((1280,1280),Image.Resampling.LANCZOS)
                    region = pair
                    verify = (GUIDE+' These are matching close-ups from the source (first) and the finished image '
                              '(second). Verify the alleged defect on the second image. Trace the local boundaries, '
                              'attachments and colour relationships using the actual pixels. Coordinates refer '
                              'to the second image. Finding: '+claim+' '+crop_brief(brief))
                elif kind in ('comparison','draft-comparison','palette'):
                    # Recheck both original pixel fields for this claim, including during arbitration.
                    region=view
                    context=rect
                    overview=overview_image.copy()
                    overview.thumbnail((800,800),Image.Resampling.LANCZOS)
                    draw=ImageDraw.Draw(overview)
                    draw.rectangle(tuple(round(v*n/k) for v,n,k in zip(rect,overview.size*2,image.size*2)),outline='#ec407a',width=2)
                    verify=GUIDE+' '+question+' The last image locates the inspected area in the full composition. Use it to identify deliberate softness. Previous claim: '+claim+' Brief: '+inspection_brief
                    if kind in ('comparison','draft-comparison'):
                        overview=field_context
                        # A comparison is independently repeatable on the same two registered images.
                        # Giving the second reader the first conclusion invites it to grade the prose.
                        verify=(detail_comparison_prompt(question,brief)+' Image 3 locates the sample within the scene '
                                'and its immediate subject. Trace one specific material boundary directly on each '
                                'of the first two images. Describe how its edge or interior marks resolve, and any '
                                'new artifact actually visible in image 2.')
                if kind=='whole' and tentative:
                    record['whole_context_visible']=True
                    # A crop cannot establish that a subject, garment or prop is missing
                    # elsewhere in the scene. Keep the original picture with that evidence.
                    overview=overview_image.copy()
                    overview.thumbnail((960,960),Image.Resampling.LANCZOS)
                    verify+=(' Image 1 is a detail crop. The LAST image is the full composition. Use '
                             'the full image to establish any absence, count, outfit, location, or '
                             'orientation. Verify exactly the initial claim. If it says a position '
                             'or action was requested, quote the actual words and inspect what they '
                             'specify. Do not add a required corner, side or angle absent from the brief. '
                             'Describe unrelated visible errors under their own precise claim. Any '
                             'coordinates for an issue must be relative to image 1.')
                if kind=='previous_local':
                    overview=print_field_context(image,context,image.size)
                    verify+=(' The last image identifies the same region in the whole artwork and its '
                             'surrounding subject. Trace the reported part there. A different subject or '
                             'an unidentifiable crop does not refute this claim: '+known[rect]['symptom'])
                second=judge_view(url,region,verify,overview=overview)
                record['context_pixels']=list(context)
                record['corroboration']=second
                palette_structure=(kind=='palette' and tentative and
                                   not actionable_edit(second.get('fix')) and
                                   re.search(r'attach|connect|limb|digit|overlap|occlu|support|merg|fus(?:e|ion)|'
                                             r'anatom|paws?|fingers?|contour|接合|连接|关节|遮挡|肢体',
                                             claim,re.I))
                if second['decision']=='uncertain' and (kind not in ('comparison','draft-comparison','palette') or palette_structure):
                    # Identify the disputed shape without priming the reader with the brief or the alleged defect.
                    identify={'type':'object','properties':{'visible':{'type':'string'},'attachment':{'type':'string'}},
                              'required':['visible','attachment']}
                    blind_detail=region[-1] if palette_structure else region
                    observation=json.loads(ask(url,[blind_detail],
                        'Describe the actual objects and contours in this enlargement in under 32 words. What does the small shape attach to? If it is unidentifiable, say so. No target description is available.',
                        identify,tag=MODEL))
                    record['blind_zoom_inventory']=observation
                    overview=overview_image.copy()
                    overview.thumbnail((616,660),Image.Resampling.LANCZOS)
                    draw=ImageDraw.Draw(overview)
                    draw.rectangle(tuple(round(v*n/k) for v,n,k in zip(context,overview.size*2,image.size*2)),outline='#f04b73',width=2)
                    zoom=image.crop(context);zoom.thumbnail((720,660),Image.Resampling.LANCZOS)
                    third=arbitrate_finding(url,zoom,overview,row,second,observation)
                    if (third['decision']=='clear' and kind in ('whole','construction','contacts')
                            and second.get('operation')=='redraw' and actionable_edit(second.get('fix'))):
                        functional=inspect_disputed_action(url,image,tentative,brief,second.get('evidence') or row.get('evidence'))
                        record['independent_action_check']=functional
                        if not disputed_action_resolved(functional):
                            third=dict(second,decision='uncertain')
                            relation=functional.get('depth_inventory',{}).get('relation')
                            detail=functional.get('depth_verification',{})
                            if relation=='separated_in_space' and detail.get('matches_pose') is False:
                                third.update(operation='redraw',fix='Resolve the misleading tangent with the background. '
                                    'Use the whole scene as a depth reference. Separate the foreground silhouette from the '
                                    'distant surface edge. Preserve the subject attachment, weight and depicted action. '
                                    'Make the connection and visible ends traceable without the close-up reading as a new support.')
                            if functional.get('condition')=='visible_fault':
                                third['evidence']+=' Independent whole-part reading: '+functional['problem']
                    record['independent_context']=third
                    second=third
                if (style and second['decision']=='uncertain' and kind in ('comparison','draft-comparison')
                        and (second.get('operation')=='none' or not actionable_edit(second.get('fix')))
                        and not record.get('style_detail_treatment')):
                    treatment,rendering_clear=profile_detail_treatment(url,view,field_context,style,inspection_brief)
                    record['style_detail_treatment']=treatment
                    if rendering_clear:
                        second=dict(second,decision='clear',operation='none',fix='',target='',evidence=treatment['evidence'])
                        record['independent_context']=second
                if second['decision']=='uncertain' and kind in ('comparison','draft-comparison'):
                    record['issue_category']=issue_category(url,region,second['evidence'],inspection_brief)
                    if record['issue_category']=='unresolved_focus':
                        check=detail_reading if detail_reading is not None else independent_detail_check(url,view,overview,inspection_brief)
                        record['blind_detail_check']=check
                        if check['confirmed']:
                            second=dict(second,decision='clear',evidence=check['trace']['improvement'],operation='none',fix='',target='')
                            record['independent_context']=second
                if second['decision']=='uncertain' and kind in ('comparison','draft-comparison'):
                    # A defect in one physical part can be corrected at print scale. Verify
                    # its construction on the actual newer crop before choosing a whole redraw.
                    anchored=arbitrate_finding(url,view[1],overview,row,second,
                                               {'field':'Both scale samples show this same physical part.'})
                    record['part_verification']=anchored
                    if anchored['decision']=='local' and actionable_edit(anchored.get('fix')):
                        second=anchored
                        record['independent_context']=second
                    elif (anchored['decision']=='clear' and record.get('issue_category')=='other'
                          and record['part_verification'].get('operation')=='none'
                          and re.search(r'attach|connect|anatom|joint|limb|digit|overlap|occlu|support|'
                                        r'merg|fus(?:e|ion)|outline|接合|连接|关节|遮挡|肢体',
                                        row['evidence']+' '+second['evidence'],re.I)):
                        second=anchored
                        record['independent_context']=second
                if (second['decision']=='uncertain' and SOFT_HANDLING.search(brief) and
                        (record.get('issue_category')=='unresolved_focus' or
                         (not record.get('issue_category') and OPTICAL_SYMPTOM.search(second['evidence']) and
                          issue_category(url,region,second['evidence'],brief)=='unresolved_focus'))):
                    overview=overview_image.copy()
                    overview.thumbnail((800,800),Image.Resampling.LANCZOS)
                    outline=ImageDraw.Draw(overview)
                    outline.rectangle(tuple(round(v*n/k) for v,n,k in zip(context,overview.size*2,image.size*2)),outline='#ec407a',width=2)
                    fields={'outcome':{'enum':['intentional','defect','unresolved']},'phrase':{'type':'string'},
                            'evidence':{'type':'string'},'requested_plane':{'type':'boolean'},
                            'other_defect':{'type':'boolean'}}
                    instruction=('Image 1 locates the patch. Image 2 shows only the FINISHED print at that site. '
                                 'Name the visible part, whether it is in the foreground or background, and one actual boundary. '
                                 'Choose intentional only when an exact phrase in the brief asks for that handling at this location. '
                                 'A distant haze directive cannot explain a soft focal face, a malformed limb or a broken connection. '
                                 'Set other_defect true for a visibly damaged shape, ringing or a material flaw. Use unresolved for ambiguity. '
                                 'Use only visible evidence. Report the location in depth and the material in your own words. '
                                 'Quote the matching phrase verbatim, or leave it empty if no phrase fits. Brief: '+brief)
                    final_patch=region[-1] if isinstance(region,(list,tuple)) else region
                    intent=json.loads(ask(url,[overview,final_patch],instruction,
                                          {'type':'object','properties':fields,'required':list(fields)},tag=MODEL))
                    record['style_intent']=intent
                    if (intent.get('outcome')=='intentional' and intent.get('requested_plane') is True and
                            intent.get('other_defect') is False and requested_handling(intent.get('phrase'),brief)
                            and str(intent.get('evidence') or '').strip()):
                        focal_proof=None
                        if kind in ('comparison','draft-comparison') and small:
                            baseline=draft_image if kind=='draft-comparison' else before
                            witness_key=draft_id if kind=='draft-comparison' else prior_id
                            focal_checks=result.setdefault('focal_definition',{})
                            if witness_key not in focal_checks:
                                focal_checks[witness_key]=inspect_focal_definition(url,image,baseline,brief)
                            focal_proof=focal_checks[witness_key]
                        if focal_proof is None or focal_proof.get('confirmed'):
                            second=dict(second,decision='clear',evidence=intent['evidence'],operation='none',fix='',target='')
                            record['independent_context']=second
                        elif focal_proof.get('pixels'):
                            record['unresolved_focal_pixels']=focal_proof['pixels']
                            record['issue_category']='unresolved_focus'
                            second=dict(second,decision='uncertain',operation='none',fix='',target='focal detail',
                                        evidence='The requested distant handling is visible. The matched native '
                                        'samples do not establish improved definition of '+focal_proof['location']['feature']+'.')
                            record['independent_context']=second
                if second['decision']=='uncertain' and plateau_candidate(record):
                    baseline=draft_image if kind=='draft-comparison' else before
                    baseline_id=draft_id if kind=='draft-comparison' else prior_id
                    resolved=verify_secondary_field(url,record,view,image,baseline,baseline_id,brief,result)
                    if resolved:
                        second=resolved
                        record['independent_context']=resolved
                anchor=known[rect]['box'] if kind=='previous_local' else tentative
                if (anchor and second['decision'] in ('local','uncertain') and
                        kind not in ('comparison','draft-comparison','palette')):
                    mapped=map_box(second,context,image.size)
                    if mapped and not boxes_agree(anchor,mapped):
                        record['mislocalized_context']={'intended_box':anchor,'observed_box':mapped,'reading':second}
                        claim=known[rect]['symptom'] if kind=='previous_local' else row['evidence']
                        second,context=recheck_fixed_site(url,image,anchor,claim,brief)
                        record['localized_context_pixels']=list(context)
                        record['independent_context']=second
                        region=image.crop(context)
                        if second['decision']!='clear' and not boxes_agree(anchor,map_box(second,context,image.size)):
                            # The wider reader never corroborated this location. Keep the
                            # original issue here until it can be resolved on actual pixels.
                            second=dict(row,decision='uncertain')
                            context=rect
                            record['independent_context']=second
                if second['decision']!='clear' and kind in ('whole','construction','contacts'):
                    bounds=map_box(second,context,image.size) or map_box(row,rect,image.size)
                    claim=row['evidence']+' '+second['evidence']
                    point=verified_wrist_at(preliminary,image,bounds,claim)
                    if point:
                        located=inspect_located_attachment(url,image,point,brief)
                        record['localized_attachment']={**located,'source_point':point}
                        if located['confirmed']:
                            second=dict(second,decision='clear',operation='none',target='',fix='',evidence=located['trace'])
                            record['independent_context']=second
                        elif (located['same_disputed_part'] is True and located['visible_fault'] is True
                              and actionable_edit(located['drawn_correction']) and located['trace'].strip()):
                            second=dict(second,decision='local',operation='redraw',target='hand and wrist',
                                        evidence=located['trace'],fix=located['drawn_correction'])
                            record['independent_context']=second
                if second['decision']!='clear':
                    bounds=map_box(second,context,image.size) or map_box(row,rect,image.size)
                    if second.get('decision')=='local' and kind not in ('palette','comparison','draft-comparison'):
                        identity=verify_part_identity(url,image,bounds,second,row['evidence'])
                        if identity:
                            record['part_identity']=identity
                            if identity['disproved']:
                                second=dict(second,decision='clear',operation='none',target='',fix='',evidence=identity['verification']['trace'])
                                record['independent_context']=second
                if second['decision']!='clear':
                    bounds=map_box(second,context,image.size) or map_box(row,rect,image.size)
                    if second['decision'] in ('uncertain','local') and second.get('operation')=='redraw':
                        contact=verify_depicted_connection(url,image,bounds,row['evidence']+' '+second['evidence']+
                            ' Suggested edit: '+str(second.get('fix','')),brief)
                        if contact:
                            record['visible_connection']=contact
                            if contact['disproved']:
                                second=dict(second,decision='clear',operation='none',target='',fix='',evidence=contact['verification']['trace'])
                                record['independent_context']=second
                if second['decision']=='local' and intact_description(second):
                    bounds=map_box(second,context,image.size) or map_box(row,rect,image.size)
                    redraw_check=check_disputed_redraw(url,image,bounds,second,row['evidence'],brief)
                    if redraw_check:
                        record['disputed_redraw']=redraw_check
                        if redraw_check['disproved']:
                            second=dict(second,decision='clear',operation='none',target='',fix='',evidence=redraw_check['verification']['trace'])
                            record['independent_context']=second
                if second['decision']=='uncertain' and kind in ('whole','construction','contacts','subject','comparison','draft-comparison'):
                    offscreen=verify_outside_crop(url,image,brief,second['evidence'])
                    if offscreen:
                        record['whole_scene_location']=offscreen
                        if offscreen['confirmed']:
                            cross=dict(second,decision='clear',operation='none',fix='',target='',evidence=offscreen['check']['evidence'])
                            if kind in ('comparison','draft-comparison'):
                                # The missing contact now has its own native inspection. Still verify that
                                # the two ORIGINAL comparison samples agree in sharpness, ink and material.
                                optical=compare_local_definition(url,view)
                                record['definition_at_original_site']=optical
                                if optical['condition']=='well_defined' and optical['visible_edges'].strip():
                                    cross=dict(cross,evidence=optical['visible_edges'])
                                else:
                                    cross=dict(second,decision='uncertain',operation='none',fix='',target='print detail',
                                               left=0,top=0,right=1000,bottom=1000,
                                               evidence=optical['visible_edges'] or 'Definition could not be established at the original site.')
                                    record['issue_category']='unresolved_focus'
                                context=rect
                                region=view
                            second=cross
                            record['independent_context']=second
                if second['decision']!='clear':
                    bounds=map_box(second,context,image.size) or map_box(row,rect,image.size)
                    framing=verify_frame_exit(url,image,overview_image,bounds,
                        row['evidence']+' '+second['evidence']+' '+second['fix'],brief)
                    if framing:
                        record['physical_border_check']=framing
                        if framing['explained']:
                            second=dict(second,decision='clear',operation='none',target='',fix='',evidence=framing['trace'])
                            record['independent_context']=second
                disagreement=(kind=='previous_local' and known[rect].get('same_candidate')
                              and second['decision']=='clear'
                              and confirmed_current_concern(prior_reading,known[rect]['observed_finding']))
                if disagreement:
                    initial=prior_reading['current_condition']['trace']
                    second=dict(second,decision='uncertain',operation='none',fix='',
                                evidence='Inspection of the same part gave conflicting readings. '+initial)
                    record['independent_context']=second
                if second['decision']!='clear':
                    box=anchor if disagreement else map_box(second,context,image.size) or map_box(row,rect,image.size)
                    verdict=second['decision']
                    if not actionable_edit(second.get('fix')) and second.get('operation')=='redraw':
                        second=dict(second,operation='none',fix='')
                        verdict='uncertain'
                    if verdict=='local' and box:
                        first_box=map_box(row,rect,image.size)
                        corroborating_box=map_box(record['corroboration'],record['context_pixels'],image.size)
                        if not boxes_agree(box,corroborating_box):corroborating_box=None
                        prior_box=known[rect]['box'] if kind=='previous_local' else None
                        box=repair_extent(box,[first_box,corroborating_box,prior_box])
                        for axis in (0,1):
                            if box[axis+2]-box[axis]<12:
                                box[axis]=min(988,max(0,(box[axis]+box[axis+2])//2-6))
                                box[axis+2]=box[axis]+12
                    if verdict=='local' and (not box or second.get('operation')=='none'
                                                 or not actionable_edit(second.get('fix'))):verdict='uncertain'
                    if verdict not in ('local','global','uncertain'):raise ValueError('无效的复审结果')
                    result.update(status=verdict,issue={'box':box,'operation':second.get('operation','redraw'),'fix':second['fix'],'target':second['target'],
                                                        'symptom':second['evidence']})
                    if (verdict=='uncertain' and row.get('operation')=='remove_forbidden'
                            and second.get('operation')=='none' and box and 0<(box[2]-box[0])*(box[3]-box[1])<60000):
                        plan=exclusion_repair(url,image,box,brief,exclusion_clauses,second['evidence'])
                        if plan:
                            record['exclusion_repair']=plan
                            operation='redraw' if plan['action']=='clear_surface' else 'remove_forbidden'
                            result['issue'].update(operation=operation,target=plan['part'],fix=plan['edit'],category='other')
                    if small and result['issue']['operation']!='remove_forbidden' and 'category' not in result['issue']:
                        result['issue']['category']=record.get('issue_category') or issue_category(url,region,second['evidence'],inspection_brief)
            if result['status']=='running' and needs_brief_after_clearance(record):
                missing=check_brief_after_clearance(url,image,overview_image,brief,record)
                if missing:
                    result.update(status='local',issue=missing)
            record['elapsed_seconds']=round(time.monotonic()-started,2)
            result['views'].append(record)
            store(report,result)
            if result['status']!='running':
                print('终审退回',result['issue']['symptom'],flush=True);return result
            if (i+1)%8==0:print(f'已审 {i+1}/{len(windows)} 个视图',flush=True)
        result['status']='pass'
        store(report,result)
        return result

def same_composition(original,candidate,brief):
    """Check that a newly sampled source still depicts the approved composition."""
    images=[]
    for path in (original,candidate):
        with Image.open(path) as source:
            image=source.convert('RGB')
            image.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            images.append(image)
    schema={'type':'object','properties':{'same':{'type':'boolean'},'evidence':{'type':'string'}},
            'required':['same','evidence']}
    question=('The first image is the approved composition. Compare the second image to it. Verify the same subject identity, number, action, pose, framing, medium, palette, lighting and spatial relationships. '
              'Allow differences in fine brush marks. If an important change is visible or uncertain, answer false. Brief: '+brief)
    with backend(MODEL) as url:
        answer=json.loads(ask(url,images,question,schema,tag=MODEL))
    return answer.get('same') is True and isinstance(answer.get('evidence'),str) and bool(answer['evidence'].strip())

REPAIR_LAYOUT_REVISION = 'reviewed-print-layout-1'


def layout_landmarks(reference, print_image):
    """Measure registration and locate edits independently of the written brief."""
    import cv2
    import numpy as np

    a = np.asarray(reference)
    b = np.asarray(print_image.resize(reference.size, Image.Resampling.LANCZOS))
    height, width = a.shape[:2]
    gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (a, b)]
    orb = cv2.ORB_create(nfeatures=1000, edgeThreshold=12)
    (ka, da), (kb, db) = [orb.detectAndCompute(image, None) for image in gray]
    points = []
    if da is not None and db is not None:
        for match in cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db):
            if match.distance > 45:
                continue
            x, y = ka[match.queryIdx].pt
            u, v = kb[match.trainIdx].pt
            if math.hypot(x-u, y-v) <= max(width, height)*.012:
                points.append((int(4*x/width), int(4*y/height)))
    labs = [cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2LAB), (9,9), 2)
            .astype('float32') for image in (a,b)]
    delta = np.linalg.norm(labs[0]-labs[1],axis=2)
    changed = cv2.morphologyEx((delta>22).astype('uint8'), cv2.MORPH_CLOSE,
                               np.ones((5,5), dtype='uint8'))
    count, _, stats, _ = cv2.connectedComponentsWithStats(changed)
    regions = []
    for index in sorted(range(1,count), key=lambda i: -int(stats[i,4]))[:5]:
        x,y,w,h,area = map(int, stats[index])
        if area >= width*height*.0008:
            regions.append([round(1000*v/n) for v,n in zip((x,y,x+w,y+h),(width,height)*2)])
    return dict(registered_landmarks=len(points), occupied_cells_of_16=len(set(points)),
                changed_fraction=round(float((delta>22).mean()),4), changed_regions=regions)


def reviewed_print_layout(original, candidate, brief, report):
    from construction_review import LARGE
    key = dict(revision=REPAIR_LAYOUT_REVISION, original_sha256=fingerprint(original),
               print_sha256=fingerprint(candidate), brief_sha256=hashlib.sha256(brief.encode()).hexdigest(),
               model_id=model_identity(LARGE))
    if report.is_file():
        previous=json.loads(report.read_text())
        if key['model_id'] and all(previous.get(k)==v for k,v in key.items()):
            return previous
    panels=[]
    for path in (original,candidate):
        with Image.open(path) as src:
            image=src.convert('RGB')
            image.thumbnail((824,824),Image.Resampling.LANCZOS)
            panels.append(image)
    a,b=panels
    evidence=layout_landmarks(a,b)
    question=('Compare these two views of one proposed illustration. Left is the baseline and right '
              'a locally revised print. Look at the images side by side. Name each main subject and '
              'identify corresponding physical landmarks and their positions in each panel. Does the '
              'new print retain identity, subject count, overall pose, scene, medium, viewpoint, crop '
              'and lighting? A bounded correction to a garment, marking, prop outline, joint or '
              'contact is permitted when subjects and their action remain. Missing or replaced '
              'subjects and materially shifted poses or framing fail even if colors match. '
              'Consider only differences actually visible BETWEEN panels. Give the exact location '
              'and evidence of any mismatch. Other print-quality checks follow separately.')
    board=Image.new('RGB',(a.width+b.width+12,max(a.height,b.height)),(127,127,127))
    board.paste(a,(0,0));board.paste(b,(a.width+12,0))
    fields={'alignment':{'enum':['retained','different','uncertain']},
            'landmarks':{'type':'string'},'differences':{'type':'string'}}
    with backend(LARGE) as address:
        reading=json.loads(ask(address,[board],question,{'type':'object','properties':fields,
                                'required':list(fields)},tag=LARGE))
    passed=(reading['alignment']=='retained' and bool(reading['landmarks'].strip())
            and bool(reading['differences'].strip()))
    if passed and evidence['changed_fraction']>.45 and evidence['occupied_cells_of_16']<3:
        passed=False
        reading=dict(reading,differences=reading['differences']+
                     ' Widespread color changes and fewer than three registered grid cells require a new layout check.')
    result=dict(**key,measurement=evidence,reading=reading,eligible_for_inspection=passed)
    store(report,result)
    return result
