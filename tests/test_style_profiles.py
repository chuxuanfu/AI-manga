from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/studio_pipeline'))
import art_direction
from focus_print import profile_print
from print_judge import profile_detail_treatment
from production import workmanship_confirmed
from style_profiles import PROFILES, PROFILE_REVISION, abstract_description, choose_profile


class StyleProfileTests(unittest.TestCase):
    def test_abstract_planning_supplies_an_unambiguous_scene_description(self):
        brief='An amber curve over a broad blue color field.'
        model_description='An amber curve against a seamless blue color field.'
        with patch('evidence.backend', return_value=nullcontext('local')), \
                patch('evidence.ask', return_value=json.dumps({'description':model_description,'scene_quote':''})) as ask:
            description,scenery=abstract_description(brief,brief)
            self.assertFalse(scenery)
            self.assertIn('seamless blue background',description)
            self.assertNotIn('field',description)
            self.assertIn(brief,ask.call_args.args[2])

    def test_abstract_background_finding_can_override_an_appealing_candidate(self):
        with TemporaryDirectory() as tmp:
            candidate = Path(tmp)/'draft.png'
            Image.new('RGB', (160,90)).save(candidate)
            first = {'style_fit':'on_target', 'overall_finish':'exhibition_ready',
                     'brief_and_structure':'sound'}
            background = {'content':'literal_scenery', 'evidence':'Grass covers the lower half.'}
            with patch.object(art_direction, 'backend', return_value=nullcontext('local')), \
                    patch.object(art_direction, 'model_identity', return_value='local'), \
                    patch.object(art_direction, 'ask', side_effect=[json.dumps(first),json.dumps(background)]):
                result = art_direction.assess(candidate, 'A bronze ribbon on a plum color field.',
                                              style=PROFILES['abstract'], abstract_scenery=False)
            self.assertEqual(result['reading']['style_fit'], 'off_target')
            self.assertEqual(result['reading']['style_evidence'], background['evidence'])

    def test_abstract_fallback_preserves_color_fields_without_setting_one_outdoors(self):
        brief='An amber curve over a deep indigo field, with a soft depth of field.'
        with patch('evidence.backend', side_effect=RuntimeError('offline reader not ready')):
            description,scenery=abstract_description(brief,brief)
        self.assertIsNone(scenery)
        self.assertIn('deep indigo background',description)
        self.assertIn('depth of field',description)

    def test_manual_choice_wins_and_auto_uses_the_intended_medium(self):
        for explicit, medium, planned, brief, expected in (
            ('photography', 'anime illustration', 'anime', 'An anime illustration.', 'photography'),
            ('auto', '工业摄影', 'unspecified', '一辆摩托车。', 'photography'),
            ('auto', '', 'abstract', 'A luminous ribbon winding through open space.', 'abstract'),
            ('auto', 'manga', 'unspecified', 'A cat next to a wall photograph.', 'anime'),
            ('auto', 'watercolor', 'other', 'A watercolor portrait.', None),
            ('auto', '', 'unspecified', '抽象极简壁纸，几条无缝渐变曲线。', 'abstract'),
        ):
            with self.subTest(brief=brief, explicit=explicit):
                profile, source = choose_profile(explicit, medium, planned, brief)
                self.assertEqual(profile.name if profile else None, expected)
                if explicit != 'auto':
                    self.assertEqual(source, 'manual')

    def test_publish_requires_matching_style_and_exact_print_comparison(self):
        style = PROFILES['photography']
        evidence = dict(
            policy=art_direction.POLICY,
            reference_sha256=art_direction.fingerprint(art_direction.REFERENCE),
            model_id='local', style_profile=style.name, style_revision=PROFILE_REVISION,
            style_source_sha256='source',
            reading=dict(brief_and_structure='sound', overall_finish='exhibition_ready',
                         preference=92, structure_evidence='One cup rests on the table.',
                         cohesion='Soft window light unifies the cup and setting.',
                         focal_hierarchy='The cup has the clearest edges.',
                         surface_and_edges='The reflection follows the glaze.',
                         style_fit='on_target', style_evidence='The surface reads as ceramic.',
                         print_style='preserved', print_style_evidence='No new halos on the rim.'),
        )
        record = {'工作流':'reference-illustration-v1', 'art_policy':art_direction.POLICY,
                  'prompt':'工业摄影，一支陶瓷杯。', 'style_profile':style.name,
                  '自动定稿':{'对照指纹':'source'},
                  'reviews':[dict(hash='final', stage='final-art',
                                  review=dict(status='pass', art_direction=evidence))]}
        self.assertTrue(workmanship_confirmed(record, 'final'))
        self.assertFalse(workmanship_confirmed(record, 'modified'))
        initial_structure = evidence['reading']['structure_evidence']
        evidence['reading']['structure_evidence'] = 'The cup handle is detached from the body.'
        self.assertFalse(workmanship_confirmed(record, 'final'))
        evidence['reading']['structure_evidence'] = initial_structure
        evidence['reading']['print_style'] = 'degraded'
        self.assertFalse(workmanship_confirmed(record, 'final'))
        evidence['reading']['print_style'] = 'preserved'
        record['自动定稿']['对照指纹'] = 'different-source'
        self.assertFalse(workmanship_confirmed(record, 'final'))

    def test_print_keeps_abstract_tone_and_limits_photographic_reconstruction(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, neural = root/'draft.png', root/'neural.png'
            Image.new('RGB', (144,256), (60,90,100)).save(source)
            Image.new('RGB', (144,256), (160,190,200)).save(neural)
            for name, expected in [('abstract', (60,90,100)), ('photography', (90,120,130))]:
                with self.subTest(name=name):
                    # Abstract production does not submit a neural reconstruction.
                    reconstructed = neural if name == 'photography' else None
                    dest = profile_print(source, root/(name+'.png'), '9:16',
                                         PROFILES[name], reconstructed=reconstructed)
                    with Image.open(dest) as frame:
                        self.assertEqual(frame.size, (2160,3840))
                        self.assertEqual(frame.getpixel((1080,1920)), expected)

    def test_uncertain_style_with_positive_art_grade_is_checked_on_the_candidate_alone(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, master = root/'draft.png', root/'master.png'
            Image.new('RGB', (160,90)).save(source)
            Image.new('RGB', (320,180)).save(master)
            first = {'style_fit':'uncertain', 'overall_finish':'exhibition_ready',
                     'brief_and_structure':'sound', 'print_style':'preserved'}
            second = {'style_fit':'on_target', 'style_evidence':'Consistent light and plausible depth of field.'}
            with patch.object(art_direction, 'backend', return_value=nullcontext('local')), \
                    patch.object(art_direction, 'model_identity', return_value='local'), \
                    patch.object(art_direction, 'ask', side_effect=[json.dumps(first),json.dumps(second)]) as ask:
                result = art_direction.assess(master, 'A photographic landscape.',
                                              style=PROFILES['photography'], source=source)
            self.assertEqual(result['reading']['style_fit'], 'on_target')
            self.assertEqual(result['reading']['print_style'], 'preserved')
            self.assertEqual([len(call.args[1]) for call in ask.call_args_list], [2,1])

    def test_a_style_label_does_not_substitute_for_visual_observation(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp)/'draft.png'
            Image.new('RGB', (160,90)).save(image)
            first = {'style_fit':'on_target', 'cohesion':'on_target',
                     'brief_and_structure':'sound', 'style_evidence':' '}
            second = {'cohesion':'Violet reflections tie the curves to the background.',
                      'style_evidence':'The glass arcs use a controlled range of edges.'}
            with patch.object(art_direction, 'backend', return_value=nullcontext('local')), \
                    patch.object(art_direction, 'model_identity', return_value='local'), \
                    patch.object(art_direction, 'ask', side_effect=[json.dumps(first),json.dumps(second)]) as ask:
                result = art_direction.assess(image, 'Blue glass arcs.', style=PROFILES['abstract'])
            self.assertEqual(result['reading']['style_evidence'], second['style_evidence'])
            self.assertEqual(set(ask.call_args.args[3]['required']), set(second))

    def test_structure_recheck_protects_explicit_wallpaper_negative_space(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp)/'draft.png'
            Image.new('RGB', (160,90)).save(image)
            first = {'style_fit':'on_target', 'overall_finish':'exhibition_ready',
                     'brief_and_structure':'major_failure', 'structure_evidence':'The cup is off-center.'}
            second = {'brief_and_structure':'sound', 'structure_evidence':'The cup leaves the requested left half quiet.'}
            with patch.object(art_direction, 'backend', return_value=nullcontext('local')), \
                    patch.object(art_direction, 'model_identity', return_value='local'), \
                    patch.object(art_direction, 'ask', side_effect=[json.dumps(first),json.dumps(second)]) as ask:
                result = art_direction.assess(image, 'A cup on the right with a quiet left side.',
                                              style=PROFILES['photography'])
            self.assertEqual(result['reading']['brief_and_structure'], 'sound')
            self.assertIn('explicitly required placement', ask.call_args.args[2])

    def test_style_grade_checks_explicit_subject_count_independently(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp)/'draft.png'
            Image.new('RGB', (160,90)).save(image)
            first = {'style_fit':'on_target', 'overall_finish':'exhibition_ready',
                     'brief_and_structure':'sound'}
            inventory = {'train':{'count':2, 'cannot_count_due_to_visible_obstruction':False,
                                  'evidence':'A green train behind a separate red train.'}}
            with patch.object(art_direction, 'backend', return_value=nullcontext('local')), \
                    patch.object(art_direction, 'model_identity', return_value='local'), \
                    patch.object(art_direction, 'ask', side_effect=[json.dumps(first),json.dumps(inventory)]) as ask:
                result = art_direction.assess(image, '海岸上一列红白相间的地方电车。',
                                              style=PROFILES['anime'])
            self.assertEqual(result['reading']['brief_and_structure'], 'major_failure')
            self.assertIn('green train', result['reading']['structure_evidence'])
            self.assertNotIn('exactly 1', ask.call_args.args[2])

    def test_a_positive_label_cannot_override_a_reported_visible_fault(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp)/'draft.png'
            Image.new('RGB', (160,90)).save(image)
            first = {'style_fit':'on_target', 'overall_finish':'exhibition_ready',
                     'brief_and_structure':'sound', 'structure_evidence':'The handle is disconnected.'}
            second = {'brief_and_structure':'sound', 'structure_evidence':'The handle fails to attach to the body.'}
            with patch.object(art_direction, 'backend', return_value=nullcontext('local')), \
                    patch.object(art_direction, 'model_identity', return_value='local'), \
                    patch.object(art_direction, 'ask', side_effect=[json.dumps(first),json.dumps(second)]) as ask:
                result = art_direction.assess(image, 'Window light on a ceramic cup.',
                                              style=PROFILES['photography'])
            self.assertEqual(result['reading']['brief_and_structure'], 'uncertain')
            self.assertIn('handle is disconnected', ask.call_args.args[2])

    def test_an_unresolved_explicit_count_cannot_pass(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp)/'draft.png'
            Image.new('RGB', (160,90)).save(image)
            first = {'style_fit':'on_target', 'overall_finish':'exhibition_ready',
                     'brief_and_structure':'sound'}
            partial = {'train':{'count':1, 'cannot_count_due_to_visible_obstruction':True,
                                'evidence':'A second carriage may be separate.'}}
            answers = [json.dumps(first),json.dumps(partial),json.dumps(partial)]
            with patch.object(art_direction, 'backend', return_value=nullcontext('local')), \
                    patch.object(art_direction, 'model_identity', return_value='local'), \
                    patch.object(art_direction, 'ask', side_effect=answers) as ask:
                result = art_direction.assess(image, 'There is one train on the hillside.',
                                              style=PROFILES['anime'])
            self.assertEqual(result['reading']['brief_and_structure'], 'uncertain')
            self.assertIn('not a visible connection', ask.call_args.args[2])

    def test_intentional_style_detail_requires_readable_forms_and_no_artifact(self):
        sample = Image.new('RGB', (64,64))
        reading = {'treatment':'intentional', 'required_forms_readable':True,
                   'visible_artifact':False, 'evidence':'The rim is legible against a smooth painted fill.'}
        for overrides, expected in (({},True), ({'visible_artifact':True},False),
                                    ({'required_forms_readable':False},False), ({'evidence':''},False)):
            with self.subTest(overrides=overrides), \
                    patch('print_judge.ask', return_value=json.dumps({**reading,**overrides})) as ask:
                _, clear = profile_detail_treatment('local', [sample,sample], sample, PROFILES['anime'], 'A planter.')
                self.assertEqual(clear, expected)
                self.assertEqual(len(ask.call_args.args[1]), 3)
