"""Medium-specific generation, print and visual review for local wallpapers."""
from dataclasses import dataclass
import json
import re


@dataclass(frozen=True)
class StyleProfile:
    name: str
    label: str
    medium: str
    draft: str
    finish: str
    review: str
    restoration_weight: float


PROFILES = {
    'anime': StyleProfile(
        'anime', '日系漫画', 'Japanese anime illustration',
        'Create a Japanese anime key visual. Give the setting its own composition. Use selective tapered lines, '
        'clear grouped shadows, depth and reflected color. Keep highlights selective and preserve the requested palette. '
        'Follow specific media such as watercolor or manga ink when requested.',
        'Retain the authored line weight, clean color blocks and quiet distant edges. Add only material marks supported '
        'by the illustration. Reject doubled contours, noisy fill and plastic highlights.',
        'Judge line weight, readable shadow shapes, facial expression, material boundaries and the shared lighting '
        'of subject and environment. Accept deliberate stylized proportions and simple color blocks.',
        .72,
    ),
    'photography': StyleProfile(
        'photography', '写实摄影', 'photorealistic photography',
        'Create a believable photograph with coherent optics, one plausible exposure, natural surface roughness and '
        'consistent reflections and cast shadows. Preserve the requested lighting and color relationships. Keep microcontrast '
        'selective and highlight transitions gradual. A real lens records soft edges as well as sharp edges.',
        'Retain the camera-like tonal transitions, material roughness, depth of field and light direction. Treat newly '
        'outlined edges, sharpening halos, lacquered surfaces, repeated noise and changed reflections as degradation.',
        'Judge whether the whole result could be a camera exposure. Check perspective, depth of field, scale, surface '
        'roughness, reflections and light. Reject conspicuously rendered, HDR-like or oversharpened results. '
        'Accept deliberate film grain, saturated stage lighting and optical softness when called for.',
        .30,
    ),
    'abstract': StyleProfile(
        'abstract', '抽象设计', 'abstract design',
        'Compose a full-bleed abstract wallpaper. Establish a coherent hierarchy through scale, shape, palette and '
        'negative space. Use clean silhouettes and controlled light transitions suited to the requested material. '
        'Interpret a field of color as a continuous background plane. Keep the artwork non-representational '
        'unless the brief explicitly describes a real-world object or scene to abstract. '
        'Keep requested smooth gradients free of mottled noise. Concentrate material texture where the brief calls for it.',
        'Preserve the intended gradient, silhouette and negative space. Leave smooth areas clean. Allow deliberate '
        'hard-edged geometry or texture. Check for banding, repeating speckles, accidental contour echoes and seams.',
        'Judge the shape rhythm, palette, depth, negative space and balance. Evaluate whether the gradients, edges '
        'and optical effects match the requested design. When the brief calls for an abstract color field, a literal '
        'landscape, room or horizon is a medium mismatch. Judge deliberate nonrepresentational compositions as design.',
        0.,
    ),
}

PROFILE_OPTIONS = ('auto', *PROFILES)
PROFILE_REVISION = 'wallpaper-style-v1'

_MEDIUM = {
    'anime': r'\b(?:anime|manga|cel[- ]shad\w*)\b|漫画|漫畫|动漫|動漫|动画|アニメ|マンガ|日系商业插画',
    'photography': r'\b(?:photograph\w*|photoreal\w*|(?:analog|film|35mm) photo\w*)\b|摄影|攝影|照片|实拍|寫實攝影',
    'abstract': r'\b(?:abstract|nonfigurative|nonrepresentational|generative art)\b|抽象|非具象',
}

_COLOR_FIELD = re.compile(
    r'\b(?P<shade>(?:(?:deep|dark|pale|light|soft|muted|bright|dusty|warm|cool|saturated)\s+)*'
    r'(?:blue|green|red|purple|violet|plum|indigo|cyan|teal|ochre|amber|yellow|orange|pink|black|white|'
    r'gr[ae]y|cream|lilac|mauve|lavender|olive|gold|silver|bronze|brown))'
    r'(?:\s+colou?r)?\s+field(?!\s+of\b)\b', re.I,
)


def choose_profile(requested, medium, planned, brief):
    if requested != 'auto':
        return PROFILES[requested], 'manual'
    name = next((name for name, pattern in _MEDIUM.items() if re.search(pattern, medium, re.I)), None)
    if name:
        return PROFILES[name], 'automatic'
    if planned in PROFILES:
        return PROFILES[planned], 'automatic'
    # Only the opening style declaration is considered here. A scene may contain
    # a photograph or an abstract painting without adopting its medium.
    opening = re.split(r'[，,。.!！;；:\n]', brief.strip(), maxsplit=1)[0]
    if len(opening) <= 70:
        matches = [name for name, pattern in _MEDIUM.items() if re.search(pattern, opening, re.I)]
        if len(matches) == 1:
            return PROFILES[matches[0]], 'automatic'
    return (None, 'other-medium') if medium else (PROFILES['anime'], 'default')


def abstract_description(brief, caption):
    """Turn figurative background language into explicit visual instructions for drawing."""
    from evidence import REVIEW_MODEL, ask, backend

    question=(
        'Translate the brief into one literal English description for drawing an abstract wallpaper. '
        'Preserve the named shapes, palette, position, material and light. Translate ambiguous wording '
        'into its visual meaning. A field of a named color is a seamless background of that color. '
        'Terms about movement can describe curves and rhythm. Only include a real-world scene when '
        'the brief clearly asks to abstract that scene. Put an exact phrase specifying identifiable real '
        'scenery in scene_quote. Write NONE for a composition of materials and shapes, or when wording about '
        'a field names only a color. Describe a color-based '
        'backdrop as a continuous background, including the deliberately empty region. Brief: '+brief
    )
    fields={'type':'object','properties':{
        'description':{'type':'string'},'scene_quote':{'type':'string'},
    },'required':['description','scene_quote']}
    description,scenery=caption,None
    try:
        with backend(REVIEW_MODEL) as url:
            result=json.loads(ask(url,[],question,fields,tag=REVIEW_MODEL))
        description=result['description'].strip() or caption
        quote=result['scene_quote'].strip()
        scenery=bool(quote and quote.casefold()!='none' and quote.casefold() in brief.casefold())
    except (OSError,RuntimeError,ValueError,AttributeError):
        pass
    translated_fields=0
    if scenery is not True:
        description,translated_fields=_COLOR_FIELD.subn(r'\g<shade> background',description)
    if scenery is False or (scenery is None and translated_fields):
        description=('Isolated abstract forms against an uninterrupted tonal background extending across the canvas. '
                     +description)
    return description,scenery
