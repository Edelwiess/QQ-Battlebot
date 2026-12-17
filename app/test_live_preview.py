from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from live_preview import commands,post_replies
from auto_layout import choose_battle

class TestLive(unittest.TestCase):
    def test_short_command_and_level_override(self):
        self.assertIsNone(commands('分析 15 16'))
        self.assertIsNone(commands('分析 15 14 13'))
        self.assertIsNone(commands('分析 63ffc8c0'))
        self.assertEqual(commands('分析 12 15'),(0,[12,15]))
        self.assertEqual(commands('分析 12'),(0,[12]))
        self.assertEqual(commands('分析'),(0,None))
    def test_battle_layout_requires_two_valid_decks_per_row(self):
        def conf(values):
            return [(None,None,x) for x in values]
        self.assertEqual(choose_battle(conf([.9]*16+[.5]*16)),1)
        self.assertEqual(choose_battle(conf([.9]*32)),2)
        self.assertIsNone(choose_battle(conf([.9]*24+[.5]*8)))
        self.assertIsNone(choose_battle(conf([.5]*32)))
    def test_report_only_checks_the_first_slot_of_each_player(self):
        from unittest.mock import patch
        from PIL import Image
        import numpy as np
        import scan
        players=[dict(hq=12,hq_score=.99,cards=[dict(level=12,level_score=.99) for _ in range(8)])
                 for _ in range(4)]
        raw=dict(language="zh",scale=1,origin=(0,0),players=players)
        for rows in (1,2):
            fixture=dict(raw,players=players[:rows*2])
            statuses=[(True,False,20),(False,True,10),(False,False,0),(True,False,20)][:rows*2]
            bank=np.array([[1.],[0.]],dtype=np.float32)
            with patch.object(scan.Image,'open',return_value=Image.new('RGB',(765,785))), \
                 patch.object(scan,'Catalog'), patch.object(scan,'battle_cards',return_value=fixture), \
                 patch.object(scan,'art_bank',return_value=(bank,['card','other'],1)), \
                 patch.object(scan,'feature',return_value=np.ones(1,dtype=np.float32)), \
                 patch.object(scan,'read_hq',return_value=(12,.9,.2)), \
                 patch.object(scan,'crown_mark',side_effect=statuses) as mark:
                data,issues,debug=scan.report(None,rows)
                self.assertEqual(mark.call_count,rows*2)
                self.assertEqual([p['cards'][0]['ace'] for p in data['players']],
                                 [status[0] for status in statuses])
                self.assertTrue(all(not card['ace'] for p in data['players'] for card in p['cards'][1:]))
                self.assertEqual(issues,[scan.POS[1]+'上1王牌'])

    def test_battle_with_two_unread_hqs_still_renders_both_charts(self):
        from unittest.mock import patch
        from copy import deepcopy
        import analyze as mod
        import live_preview as live
        from PIL import Image
        def inputs():
            return {"players":[{"hq":q,"cards":[dict(card_id="US_Jeep",level=lv,ace=False) for _ in range(8)]}
                               for q,lv in [(12,14),(11,12),(13,13),(12,10)]]}
        standalone=[]
        def chart(result,*args):
            standalone.append(deepcopy(result))
            return Image.new("RGB",(9,9))
        with TemporaryDirectory() as temp, patch.object(mod,'chart',side_effect=chart):
            out=Path(temp)
            with patch.object(live,'auto_report',return_value=('2v2',inputs(),[])):
                full,images=live.local_run(None,out)
                self.assertEqual(len(images),2)
            with patch.object(live,'auto_report',return_value=('2v2',inputs(),[live.POS[1]+chr(22823)+chr(26412),live.POS[2]+chr(22823)+chr(26412)])):
                diag={}
                partial,images=live.local_run(None,out,diagnostic=diag)
                self.assertEqual(diag['hq_unread'],[live.POS[1],live.POS[2]])
                self.assertEqual(len(images),2)
                self.assertTrue(all(p.is_file() for p in images))
        self.assertEqual(full.splitlines(),partial.splitlines()[:-1])
        self.assertEqual(standalone[0]['comparison'],standalone[1]['comparison'])
        self.assertEqual([p['hq'] for p in standalone[1]['players']],[12,'?','?',12])
        self.assertEqual([p['relative_lpi'] for p in standalone[1]['players']][1:3],[None,None])

    def test_reply_upload_and_messages(self):
        calls=[]
        def post(path,d,auth):
            calls.append((path,d,auth))
            return {'file_info':'mock-attachment'} if path.endswith('/files') else {'id':'mock-message'}
        with TemporaryDirectory() as p:
            f=Path(p)/'demo.png'; f.write_bytes(b'chart')
            self.assertEqual(post_replies(post,'mock','grp','msg','summary',[f,f]),(2,[]))
        self.assertEqual([c[1]['msg_seq'] for c in calls if c[0].endswith('/messages')],[1,2,3])
        self.assertTrue(all(c[0].startswith('/v2/groups/grp/') for c in calls))
        self.assertEqual([c[1]['srv_send_msg'] for c in calls if c[0].endswith('/files')],[False,False])
