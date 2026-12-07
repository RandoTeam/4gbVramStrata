"""Regression tests for the real chat-pane helpers, executed by Node when available."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path


CHAT = Path(__file__).resolve().parent / "web" / "chat.js"


def slice_between(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a:src.index(end, a)]


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class ChatUiFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = CHAT.read_text(encoding="utf-8")
        cls.prelude = slice_between(cls.src, "const ESC =", "function showAuth")
        cls.markdown = slice_between(cls.src, "function codeHTML(body, lang)", "function scroll(force)")
        cls.send = slice_between(cls.src, "function send()", "/* ---- Answer now")
        cls.extras = slice_between(cls.src, "function extraChanged(e)", "function note(text)")
        cls.sampling = slice_between(cls.src, "function sampling()", "function send()")
        cls.request_body = slice_between(cls.src, "function chatRequestBody(messages)", "async function stream(")
        cls.reducer = slice_between(cls.src, "function reduceToolEvent(asst, frame)", "function chatRequestBody(")

    def run_js(self, js: str):
        result = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_markdown_blocks_inline_and_safe_links(self):
        js = (
            self.prelude
            + "\nlet uid = 0;\n"
            + self.markdown
            + "\nconst html = md('# Heading\\n\\n1. first\\n2) second\\n\\n- one\\n  - nested\\n\\n| A | B |\\n|:---|---:|\\n| x | y |\\n\\n> quote\\n\\n---\\n\\n"
            + "**bold** __also bold__ *italic* ~~gone~~ `inline` [safe](https://example.com/a) [bad](javascript:alert(1)) https://example.org/a.,');\n"
            + "const fence = md('```js\\nconst x = 1;\\n```');\n"
            + "const live = md('```python\\nprint(1)', true);\n"
            + "console.log(JSON.stringify({html, fence, live}));"
        )
        out = self.run_js(js)
        html = out["html"]
        self.assertIn("<ol>", html)
        self.assertIn("<ul>", html)
        self.assertNotIn("<ul></ul>", html)
        self.assertIn('<div class="chat-table-wrap"><table>', html)
        self.assertIn("<blockquote>", html)
        self.assertIn("<hr>", html)
        self.assertIn('href="https://example.com/a"', html)
        self.assertIn('href="https://example.org/a"', html)
        self.assertNotIn('href="javascript:', html)
        for token in ("<strong>bold</strong>", "<em>italic</em>", "<del>gone</del>", "<code>inline</code>"):
            self.assertIn(token, html)
        self.assertIn('class="chat-code"', out["fence"])
        self.assertIn("const x = 1;", out["fence"])
        self.assertIn('class="chat-code"', out["live"])
        self.assertIn("print(1)", out["live"])
        self.assertNotIn("```", out["live"])

    def test_user_turn_renders_before_run(self):
        js = (
            "const state = {busy:false, files:[], extras:{jsonMode:'off'}};\n"
            "const refs = {input:{value:'hello'}}; const events=[];\n"
            "const active = () => ({title:'New chat',messages:[]});\n"
            "const renderFiles=()=>{}; const saveChats=()=>{}; const renderSessions=()=>{};\n"
            "const updateSendState=()=>events.push('updateSendState');\n"
            "const renderThread=()=>events.push('renderThread'); const run=()=>events.push('run');\n"
            "const banner=()=>{};\n"
            + self.send
            + "\nsend(); console.log(JSON.stringify(events));"
        )
        events = self.run_js(js)
        self.assertLess(events.index("renderThread"), events.index("run"))
        self.assertLess(events.index("updateSendState"), events.index("renderThread"))

    def test_request_defaults_tool_opt_in_and_thinking_toggle(self):
        js = (
            "const LS_CFG='cfg', LS_EXTRAS='extras';\n"
            "const DEFAULTS={effort:'auto',temperature:null,top_p:null,max_tokens:0,system:''};\n"
            "const EXTRA_DEFAULTS={webSearch:false,mcpTools:false,lastEffort:'medium',reasoning_budget_tokens:0,top_k:null,min_p:null,repeat_penalty:null,seed:null,autoCollapseThink:true,jsonMode:'off',jsonSchema:''};\n"
            "const EFFORTS=['auto','none','minimal','low','medium','high','xhigh','max'];\n"
            "const STORE={}; const localStorage={setItem:(k,v)=>STORE[k]=String(v)};\n"
            "const saveLS=(k,v)=>localStorage.setItem(k,JSON.stringify(v));\n"
            "const state={cfg:{...DEFAULTS},extras:{...EXTRA_DEFAULTS},mcp:{tools:2}};\n"
            "const refs={}; const $=()=>null;\n"
            + self.extras + "\n"
            + self.sampling + "\n"
            + self.request_body
            + "\nconst plain=chatRequestBody([]);\n"
            "state.extras.webSearch=true; const web=chatRequestBody([]);\n"
            "state.extras.webSearch=false; state.cfg.effort='high'; toggleThinkingState(); const off=chatRequestBody([]);\n"
            "toggleThinkingState(); const on=chatRequestBody([]);\n"
            "console.log(JSON.stringify({plain,web,off,on,cfg:state.cfg,extras:state.extras}));"
        )
        out = self.run_js(js)
        self.assertNotIn("strata_mcp", out["plain"])
        self.assertNotIn("strata_web_search", out["plain"])
        self.assertEqual(out["web"]["strata_web_search"], True)
        self.assertEqual(out["off"]["reasoning_effort"], "none")
        self.assertIs(out["off"]["enable_thinking"], False)
        self.assertEqual(out["on"]["reasoning_effort"], "high")
        self.assertIs(out["on"]["enable_thinking"], True)

    def test_tool_event_reducer_start_call_result_and_limit(self):
        js = (
            self.reducer
            + "\nconst asst={};\n"
            "reduceToolEvent(asst,{strata_mcp:{event:'start',id:'t1',server:'web',tool:'web_search',arguments:{query:'weather'}}});\n"
            "reduceToolEvent(asst,{strata_mcp:{event:'call',id:'t1',round:1}});\n"
            "reduceToolEvent(asst,{strata_mcp:{event:'result',id:'t1',ok:true,text:'Found https://example.com',ms:320,chars:24}});\n"
            "reduceToolEvent(asst,{strata_mcp:{event:'limit',round:2,message:'Round limit'}});\n"
            "console.log(JSON.stringify(asst.tool_events));"
        )
        events = self.run_js(js)
        self.assertEqual(events[0]["state"], "done")
        self.assertEqual(events[0]["server"], "web")
        self.assertEqual(events[0]["tool"], "web_search")
        self.assertEqual(events[0]["round"], 1)
        self.assertEqual(events[0]["ms"], 320)
        self.assertEqual(events[1]["state"], "skipped")


if __name__ == "__main__":
    unittest.main()
