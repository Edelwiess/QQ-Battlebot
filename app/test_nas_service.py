import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from nas_service import Group, quoted_request, Token
from unittest.mock import patch

class TestNAS(unittest.TestCase):
    def test_pair_persists_and_cannot_be_overwritten(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'group.txt'
            state=Group(path)
            self.assertFalse(state.pair('testgroup','配对 000'))
            self.assertTrue(state.pair('testgroup','配对 '+state.code))
            self.assertFalse(state.pair('anothergroup','配对 000'))
            self.assertEqual(Group(path).value,'testgroup')

    def test_analysis_requires_explicit_group_and_quote(self):
        good={"id":"msg","group_openid":"g","message_type":103,
              "msg_elements":[{"attachments":[{"content_type":"image/jpeg","url":"https://multimedia.nt.qq.com/sample"}]},{"content":"分析"}]}
        self.assertEqual(quoted_request(good,"g")[0],"msg")
        self.assertIsNone(quoted_request(good,"other"))
        good['msg_elements'][0]['attachments'][0]['url']='https://example.com/sample'
        self.assertIsNone(quoted_request(good,"g"))

    def test_token_cached(self):
        with patch('nas_service.post',return_value={'access_token':'fake','expires_in':'7200'}) as api:
            t=Token('fake')
            self.assertEqual(t.get(),'QQBot fake')
            self.assertEqual(t.get(),'QQBot fake')
            self.assertEqual(api.call_count,1)
