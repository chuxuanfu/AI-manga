"""Whole-picture selection and a bounded hand-off for cosmetic print findings."""
import hashlib
import json
from pathlib import Path
import re

from PIL import Image, ImageOps

from counts import explicit_counts
from evidence import ask, backend, model_identity
from print_judge import MODEL, fingerprint
from style_profiles import PROFILE_REVISION

POLICY = 'whole-picture-v1'
REFERENCE = Path(__file__).resolve().parents[2] / 'assets/snow-platform-finish.webp'
PHOTO_CRITERIA = 'landmark-photography-v1'
CLEAN_PHOTO_CRITERIA = 'landmark-photography-clean-wallpaper-v1'
CLEAN_WALLPAPER = 'clean, edge-to-edge photography'
PHOTO_REQUESTS = ('photorealistic travel photograph of a real world landmark',
                  'fine-art travel photography-inspired wallpaper of a real world landmark')
STRUCTURAL_CONTRADICTION = re.compile(
    r"\b(?:is|are|looks?|appears?|seems?)\s+(?:visibly\s+|structurally\s+)?"
    r"(?:broken|disconnected|detached|fused|duplicated|impossible|missing)\b"
    r"|\b(?:fails?|failing) to (?:connect|support|attach)\b",
    re.I,
)


def criteria_for(brief):
    normalized = brief.strip().casefold()
    if normalized.startswith(PHOTO_REQUESTS):
        return CLEAN_PHOTO_CRITERIA if CLEAN_WALLPAPER in normalized else PHOTO_CRITERIA
    return None


def criteria_for_style(brief, style):
    return criteria_for(brief) if style is None or style.name=='photography' else None

DIRECTION = ('Give the environment a deliberate composition of its own. Connect the subject and setting '
             'through their light, color and reflected light. Vary the edges with the material and the focus. '
             'Allow quiet passages. Reserve the most vivid color and crispest marks for chosen accents. '
             'Respect the requested medium, lighting and palette, including deliberately graphic or vivid styles.')

def anime_finish(medium):
    """Use the studio's anime finish for an unspecified medium or a plain anime request."""
    name=' '.join((medium or '').strip().casefold().replace('-',' ').split())
    return name in {'','anime','anime style','anime illustration','anime style illustration','anime key visual','manga',
                              'japanese anime','japanese anime style','japanese anime illustration','japanese anime key visual',
                              '日系动漫','日系动漫插画','动漫','动漫插画'}


def schema(fields):
    return {'type':'object','properties':fields,'required':list(fields)}

TEXT = {'type':'string'}
WHOLE = schema({
    'cohesion':TEXT, 'focal_hierarchy':TEXT, 'surface_and_edges':TEXT,
    'brief_and_structure':{'enum':['sound','major_failure','uncertain']},
    'structure_evidence':TEXT, 'overall_finish':{'enum':['exhibition_ready','needs_art_direction','uncertain']},
    'preference':{'type':'integer','minimum':0,'maximum':100},
    'direction':TEXT,
})

PHOTO = schema({
    **WHOLE['properties'],
    'photographic_appearance': {'enum': ['credible', 'obviously_synthetic', 'uncertain']},
    'landmark_identity': {'enum': ['credible', 'material_mismatch', 'uncertain']},
    'photographic_evidence': TEXT,
    'landmark_evidence': TEXT,
})

OVERLAY_FIELDS = {
    'artwork_overlay': {'enum': ['clear', 'present', 'uncertain']},
    'overlay_evidence': TEXT,
}
OVERLAY = schema(OVERLAY_FIELDS)
CLEAN_PHOTO = schema({**PHOTO['properties'], **OVERLAY_FIELDS})
STYLE_FIELDS = {
    'style_evidence': TEXT,
    'style_fit': {'type':'string', 'enum': ['on_target', 'off_target', 'uncertain']},
}
FINISH_FIELDS = {
    'print_style_evidence': TEXT,
    'print_style': {'type':'string', 'enum': ['preserved', 'degraded', 'uncertain']},
}
EVIDENCE_FIELDS=('cohesion','focal_hierarchy','surface_and_edges','structure_evidence','style_evidence',
                 'print_style_evidence','photographic_evidence','landmark_evidence','overlay_evidence')
VERDICT_LABELS=frozenset(('sound','major_failure','uncertain','exhibition_ready','needs_art_direction',
                          'on_target','off_target','preserved','degraded','clear','present','credible'))


def descriptive_evidence(value):
    return isinstance(value,str) and bool(value.strip()) and value.strip().casefold() not in VERDICT_LABELS

OVERLAY_QUESTION = (
    'Inspect the actual pixels across the top, bottom and side margins and the entire central scene. '
    'This is required to be just the photograph. Mark present for any floating or translucent type, '
    'digital or analog lock-screen clock, date, status indicator, logo, watermark, frame, device '
    'bezel, notch, button, or other graphic placed on the photograph. A real clock, number or sign '
    'attached to a building or object within the scene is allowed. Decide by perspective, surface '
    'attachment and occlusion. For example, numerals floating over sky and centered icons in the '
    'corners are graphics. Report the location and appearance of any overlay. If clear, briefly '
    'describe what is actually visible at the edges and in the sky or upper background. '
    'Choose uncertain only for a specific visible feature with unresolved attachment. '
)

PHOTO_QUESTION = (
    'Review this proposed travel-photography wallpaper from the image alone. '
    'Assess the overall composition, light and tonal restraint first, including a usable quiet area '
    'for screen icons. Then decide whether it looks like a plausible single exposure from a camera. '
    'Use visible evidence about architectural joins and repetition, scale, texture, reflected light, '
    'shadows, depth and atmosphere. Report obvious painted or rendered surfaces, synthetic-looking '
    'sharpening and contrast, impossible reflections or geometry, and repeated details that stand out. '
    'Golden-hour color, deliberate long exposure, and atmospheric softness can be real photography. '
    'Judge visible plausibility. Leave isolated retouchable imperfections to the close-up review. '
    'Separately check whether the named landmark is recognizable and its distinctive form and setting '
    'match the requested viewpoint. Record an observable cue for each verdict and choose uncertain '
    'when a view cannot support the judgment. Account for the difference in distance between foreground '
    'and horizon when evaluating scale. For a rejected picture give one change to framing, lighting '
    'or rendering that can improve the next generated candidate. '
    'Score wallpaper composition from 0 to 100. Judge photographic appearance and identity independently. '
    'Keep each evidence field concise. '
)


def assess(path, brief, *, style=None, source=None, abstract_plan=None, abstract_scenery=None):
    profile=criteria_for_style(brief,style)
    visual_brief=brief
    if abstract_plan:
        visual_brief+=(' Literal visual reading of the abstract brief: '+abstract_plan+
                       ' Use this to distinguish design terms that name color or motion from requests for scenery.')
    with Image.open(path) as candidate:
        preview=ImageOps.contain(candidate.convert('RGB'),(1536,1536) if profile else (1152,1152),Image.Resampling.LANCZOS)
    question=('You are choosing a finished wallpaper. Image 1 is an example the art director loves. '
              'Assess ONLY image 2 against the brief. Use the first picture as a guide to artistic finish, '
              'never require its palette, scene, people, season or style. First look at both as whole paintings. '
              'Look at the background on its own, how light and color unite it with the focus, which edges '
              'disappear, and whether materials feel intentionally painted. A minimalist or vivid design can '
              'achieve this in its own medium. Name visible evidence in image 2 for each aesthetic field. '
              'Would you hang this image because it achieves that quality? An intact but generic, harsh or '
              'visually disjointed image can need art direction. Score artistic preference from 0 to 100 for '
              'ranking viable alternatives. Separately check required subjects, counts, action and major '
              'anatomical or physical impossibilities. Obvious extra limbs or fused figures are major. '
              'Ignore small retouchable imperfections when judging overall finish. Give one concise actionable '
              'direction for a rejected picture or an empty direction if ready. Under 18 words per field. Brief: '+brief)
    fields=WHOLE
    if style:
        images=[preview]
        fields=PHOTO if profile else WHOLE
        if profile==CLEAN_PHOTO_CRITERIA:
            fields=CLEAN_PHOTO
        question=(
            'Assess the complete wallpaper in the last image. Identify the focal subject and whether the '
            'composition, depth, palette, shadows and background are deliberate and mutually coherent. '
            'Check the requested subjects, action and major physical construction in the chosen visual medium. '
            'Composition can use off-center subjects and deliberate negative space. Enforce a position only if '
            'the author explicitly requests it. '
            'The selected medium governs the rendering. Use the brief for subject matter and compatible treatment. '
            'Brief-and-structure means adherence to the brief and internally coherent visible structure. '
            'A minor retouchable defect is not a failure of overall finish. Score the overall preference from 0 to 100. '
            'Give one short visible observation in each aesthetic field. For style_fit use on_target when the candidate '
            'credibly achieves the medium, off_target for an observable mismatch or uncertain for a visible dispute. '
            'Judge perceived appearance even when the image is synthetic. Provide a concrete change only if rejected. '
            'Style requirements: '+style.review+' '
        )
        if profile:
            question+=PHOTO_QUESTION
        if profile==CLEAN_PHOTO_CRITERIA:
            question+=OVERLAY_QUESTION
        properties={**fields['properties'], **STYLE_FIELDS}
        if style.name=='anime' and source is None:
            with Image.open(REFERENCE) as reference:
                images.insert(0,ImageOps.contain(reference.convert('RGB'),(960,960),Image.Resampling.LANCZOS))
            question+=('The first image illustrates cohesive light, selective edges and designed backgrounds. '
                       'Use it only as a craft reference. Grade the candidate in its requested palette and setting. ')
        if source is not None:
            with Image.open(source) as baseline:
                images.insert(0,ImageOps.contain(baseline.convert('RGB'),(1152,1152),Image.Resampling.LANCZOS))
            question+=('Image 1 is the accepted composition and image 2 is the exact print candidate. '
                       'Assess print_style independently. Choose preserved when the print keeps the intended '
                       'rendering, colors and design or improves them without changing their character. '
                       'Choose degraded for clear visible damage caused by the print process. '
                       'Do not require extra texture or sharper edges just because image 2 has more pixels. '
                       'Ignore intentional depth of field, graded lighting and softness. '+style.finish+' ')
            properties.update(FINISH_FIELDS)
        fields=schema(properties)
        question+='Keep the evidence fields under 22 words each. Brief: '+visual_brief
    elif profile:
        images=[preview]
        clean=profile==CLEAN_PHOTO_CRITERIA
        question=PHOTO_QUESTION+(OVERLAY_QUESTION if clean else '')+'Brief: '+brief
        fields=CLEAN_PHOTO if clean else PHOTO
    else:
        with Image.open(REFERENCE) as reference:
            images=[ImageOps.contain(reference.convert('RGB'),(1152,1152),Image.Resampling.LANCZOS),preview]
    with backend(MODEL) as url:
        reading=json.loads(ask(url,images,question,fields,tag=MODEL))
        if style and any('</think>' in value or '<think>' in value for value in reading.values()
                         if isinstance(value,str)):
            reading=json.loads(ask(url,images,question+' Answer with visible evidence in the structured fields.',
                                   fields,tag=MODEL))
        if style:
            missing=[key for key in EVIDENCE_FIELDS if key in reading and not descriptive_evidence(reading[key])]
            if missing:
                observations=(
                    'Give one short concrete visual observation for each requested field. Name the visible object, '
                    'position, hue or boundary behind that judgment. A rating word or blank reply is insufficient. '
                    'The last image is the wallpaper being judged. If print_style_evidence is requested, compare '
                    'the same colors, surfaces and edges in the first and last images. Brief: '+visual_brief
                )
                reading.update(json.loads(ask(url,images,observations,schema(dict.fromkeys(missing,TEXT)),tag=MODEL)))
        if style and reading.get('style_fit')!='on_target' and reading.get('overall_finish')=='exhibition_ready':
            focused=('Judge only the rendering medium of this one wallpaper. Describe a visible cue and select '
                     'on_target for a convincing result, off_target for a specific contrary cue, or uncertain only '
                     'for a specific ambiguity. Judge its appearance, rather than inferring the production method. '
                     +style.review+' Brief: '+visual_brief)
            reading.update(json.loads(ask(url,[preview],focused,schema(STYLE_FIELDS),tag=MODEL)))
        initial_structure=str(reading.get('structure_evidence') or '')
        disputed_structure=reading.get('brief_and_structure')=='sound' and STRUCTURAL_CONTRADICTION.search(initial_structure)
        if (style and reading.get('overall_finish')=='exhibition_ready'
                and (reading.get('brief_and_structure')!='sound' or disputed_structure)):
            constraints=schema({key:WHOLE['properties'][key] for key in ('structure_evidence','brief_and_structure')})
            focused=(
                'Check only requested subjects, counts, action, explicitly required placement and major visible '
                'physical defects. Inspect the exact candidate. For a brief violation quote the actual required '
                'words and describe the observable mismatch. For a structure violation trace the visibly broken '
                'forms, even when the brief does not mention them. Off-center framing is allowed when it fits the '
                'brief. Use sound for compatible framing and coherent visible structure. Brief: '+visual_brief
            )
            if disputed_structure:
                focused+=' Independently confirm or refute this reported visible issue: '+initial_structure
            reading.update(json.loads(ask(url,[preview],focused,constraints,tag=MODEL)))
            if (reading.get('brief_and_structure')=='sound'
                    and STRUCTURAL_CONTRADICTION.search(str(reading.get('structure_evidence') or ''))):
                reading.update(brief_and_structure='uncertain',
                               direction='Make the reported connection or missing form visually clear.')
        counts=explicit_counts(brief,numeric_only=True) if style else {}
        if counts and reading.get('brief_and_structure')=='sound':
            field=schema({'evidence':TEXT, 'count':{'type':'integer','minimum':0},
                          'cannot_count_due_to_visible_obstruction':{'type':'boolean'}})
            inventory_prompt=(
                'Inventory each complete, visually separate instance of these scene categories from the image: '
                +', '.join(counts)+'. Count by visible outlines and actual connections regardless of color. '
                'Distinguish joined parts of the same subject from separate subjects. Exclude reflections, '
                'drawings within the scene and unidentifiable fragments. Give a location cue for every instance '
                'and say what visibly obstructs the count if anything does. Use false if the count is readable, '
                'including when you can clearly see one instance or no instances.'
            )
            inventory=json.loads(ask(url,[preview],inventory_prompt,schema(dict.fromkeys(counts,field)),tag=MODEL))
            ambiguous=[name for name in counts
                       if inventory.get(name,{}).get('cannot_count_due_to_visible_obstruction') is not False]
            if ambiguous:
                with Image.open(path) as candidate:
                    enlarged=ImageOps.contain(candidate.convert('RGB'),(1536,1536),Image.Resampling.LANCZOS)
                confirm=('Count visually distinct instances of '+', '.join(ambiguous)+'. Describe each by location. '
                         'Trace the edges and actual attachment of anything that might be a separate instance. '
                         'Alignment, similar appearance, or being on the same surface is not a visible connection. '
                         'Allow occlusion when the visible parts establish one coherent instance. If the count can '
                         'be read, use false for cannot_count_due_to_visible_obstruction.')
                reading['initial_visible_counts']=inventory.copy()
                inventory.update(json.loads(ask(url,[enlarged],confirm,schema(dict.fromkeys(ambiguous,field)),tag=MODEL)))
            conflicts=[(category,amount,row) for category,amount in counts.items()
                       if (row:=inventory.get(category,{})).get('cannot_count_due_to_visible_obstruction') is False
                       and type(row.get('count')) is int and row['count']!=amount and str(row.get('evidence') or '').strip()]
            reading['visible_counts']=inventory
            if conflicts:
                category,amount,row=conflicts[0]
                reading.update(brief_and_structure='major_failure',structure_evidence=row['evidence'],
                               direction=f'Draw exactly {amount} distinct {category} instances as requested.')
            elif any(inventory.get(name,{}).get('cannot_count_due_to_visible_obstruction') is not False
                     for name in counts):
                reading.update(brief_and_structure='uncertain',
                               structure_evidence='The explicitly requested subject count remains visually ambiguous.',
                               direction='Make the requested subjects and their separate outlines or joined parts clearly readable.')
        if style and style.name=='abstract' and abstract_scenery is False:
            background=schema({
                'evidence':TEXT,
                'content':{'type':'string','enum':['abstract_design','literal_scenery','uncertain']},
            })
            description=(
                'Inventory ONLY the visible background of this image. Classify it as literal_scenery if it shows '
                'recognizable terrain, vegetation, buildings, an actual room or a ground-and-sky horizon. A '
                'horizontal color boundary alone is not a horizon. A designed gradient or nonfigurative interwoven '
                'forms are abstract_design. Describe a specific visible cue. Do not infer setting from wording.'
            )
            observed=json.loads(ask(url,[preview],description,background,tag=MODEL))
            reading['abstract_background']=observed
            if observed.get('content')!='abstract_design':
                reading.update(style_fit='off_target' if observed.get('content')=='literal_scenery' else 'uncertain',
                               style_evidence=observed.get('evidence') or '',
                               direction='Place the requested abstract shapes against a continuous tonal backdrop.')
    evaluation={'policy':POLICY,'reference_sha256':hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
                'model_id':model_identity(MODEL),'reading':reading}
    if profile:
        evaluation['criteria']=profile
    if style:
        evaluation.update(style_profile=style.name, style_revision=PROFILE_REVISION)
        if source is not None:
            evaluation['style_source_sha256']=fingerprint(source)
    return evaluation

def overlay_clear(reading):
    evidence=reading.get('overlay_evidence')
    return reading.get('artwork_overlay')=='clear' and isinstance(evidence,str) and bool(evidence.strip())


def inspect_overlay(path):
    with Image.open(path) as candidate:
        preview=ImageOps.contain(candidate.convert('RGB'),(1536,1536),Image.Resampling.LANCZOS)
    with backend(MODEL) as url:
        return json.loads(ask(url,[preview],OVERLAY_QUESTION,OVERLAY,tag=MODEL))


def ready(evaluation,brief='', *, style=None, source_hash=None):
    row=evaluation.get('reading') or {}
    profile=criteria_for_style(brief,style)
    if evaluation.get('criteria')!=profile:
        return False
    if profile==CLEAN_PHOTO_CRITERIA and not overlay_clear(row):
        return False
    if profile and (row.get('photographic_appearance')!='credible' or row.get('landmark_identity')!='credible'
                    or not all(isinstance(row.get(k),str) and row[k].strip()
                               for k in ('photographic_evidence','landmark_evidence'))):
        return False
    if style:
        if (evaluation.get('style_profile')!=style.name or evaluation.get('style_revision')!=PROFILE_REVISION
                or row.get('style_fit')!='on_target'
                or not all(descriptive_evidence(row.get(k)) for k in
                           ('style_evidence','cohesion','focal_hierarchy','surface_and_edges','structure_evidence'))
                or STRUCTURAL_CONTRADICTION.search(str(row.get('structure_evidence') or ''))):
            return False
        if source_hash and (evaluation.get('style_source_sha256')!=source_hash
                or row.get('print_style')!='preserved'
                or not descriptive_evidence(row.get('print_style_evidence'))):
            return False
    return (evaluation.get('policy')==POLICY and bool(evaluation.get('model_id'))
            and evaluation.get('reference_sha256')==hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
            and row.get('brief_and_structure')=='sound' and row.get('overall_finish')=='exhibition_ready'
            and all(isinstance(row.get(k),str) and row[k].strip()
                    for k in ('cohesion','focal_hierarchy','surface_and_edges','structure_evidence'))
            and type(row.get('preference')) is int and 0<=row['preference']<=100)

def assessment_result(evaluation,brief, *, style=None, source_hash=None):
    row=evaluation['reading']
    passed=ready(evaluation,brief,style=style,source_hash=source_hash)
    issues=[row['structure_evidence'],row['direction']]
    if evaluation.get('criteria') in (PHOTO_CRITERIA,CLEAN_PHOTO_CRITERIA):
        issues=[row.get('photographic_evidence'),row.get('landmark_evidence'),*issues]
    if evaluation.get('criteria')==CLEAN_PHOTO_CRITERIA and not overlay_clear(row):
        issues.insert(0,row.get('overlay_evidence'))
    if style and row.get('style_fit')!='on_target':
        issues.insert(0,row.get('style_evidence'))
    if source_hash and row.get('print_style')!='preserved':
        issues.insert(0,row.get('print_style_evidence'))
    note=row['cohesion'] if passed else ' '.join(filter(None,issues))
    return dict(status='pass' if passed else 'global',score=row['preference'],note=note,
                art_direction=evaluation,expected_counts=explicit_counts(brief),regions={},issues=[])

def retouch_note(path,brief,report):
    """Keep the accepted composition when the crop is cosmetic or still inconclusive."""
    issue=report.get('issue') or {}
    if (report.get('status') not in ('local','uncertain') or report.get('overlay_check')
            or not issue.get('symptom') or issue.get('operation')=='remove_forbidden'):
        return None
    box=issue.get('box')
    with Image.open(path) as im:
        if box is None and report.get('status')=='uncertain' and list(im.size)==report.get('size'):
            # The print judge can identify a disputed focus tile without drawing a tighter box.
            from focal_edit import failed_focus
            pixels=failed_focus(report)
            if pixels:
                box=[round(v*1000/span) for v,span in zip(pixels,im.size*2)]
        if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(type(x) in (int,float) for x in box):
            return None
        l,t,r,b=box
        if not (0<=l<r<=1000 and 0<=t<b<=1000):return None
        art=im.convert('RGB')
        whole=ImageOps.contain(art,(1200,1200),Image.Resampling.LANCZOS)
        rect=tuple(round(n*s/1000) for n,s in zip(box,art.size*2))
        if rect[2]<=rect[0] or rect[3]<=rect[1]:return None
        detail=ImageOps.contain(art.crop(rect),(768,768),Image.Resampling.LANCZOS)
    fields=schema({'impact':{'enum':['cosmetic','major','uncertain']},'evidence':TEXT})
    question=('Judge the reported fault in the complete wallpaper (first) and the actual disputed area '
              '(second). Cosmetic means a small, bounded touch-up leaves the identity, action, anatomy, '
              'object function, composition and overall aesthetic intact. Major includes extra/missing '
              'subjects or limbs, broken physical relationships, explicit brief violations or widespread '
              'artifacts. A small box can contain a major fault. If ambiguous choose uncertain. '
              'Give the location and observation in concise Chinese for the retouching artist. Reported issue: '+issue['symptom']+' Brief: '+brief)
    from construction_review import LARGE
    reader=LARGE if model_identity(LARGE) else MODEL
    try:
        with backend(reader) as url:
            row=json.loads(ask(url,[whole,detail],question,fields,tag=reader))
        impact=row.get('impact')
        evidence=row.get('evidence')
        if impact not in ('cosmetic','uncertain','major') or not isinstance(evidence,str) or not evidence.strip():
            raise ValueError('局部判断缺少依据')
    except (OSError,RuntimeError,ValueError) as exc:
        impact,evidence='uncertain','局部影响尚未核实。'+str(exc)[:150]
    if impact=='major':
        return None
    return dict(box=list(box),impact=impact,finding=issue['symptom'],evidence=evidence,reader=reader)
