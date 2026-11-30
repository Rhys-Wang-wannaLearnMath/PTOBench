import importlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

MODE = Path(__file__).resolve().parents[1]


def node_script(tmp_path, socket_path):
    bridge_dir = tmp_path / 'bridge'
    bridge_dir.mkdir()
    bridge = bridge_dir / 'pi_perfetto.ts'
    shutil.copyfile(MODE / 'bridge/pi_perfetto.ts', bridge)
    specs = json.loads((MODE / 'perfetto_manifest.json').read_text())['specifications']
    (bridge_dir / 'perfetto_specs.json').write_text(json.dumps(specs))
    script = tmp_path / 'driver.mjs'
    script.write_text('''
import extension from %s;
const tools = [], handlers = {};
const pi = { registerTool: t => tools.push(t), on: (n, cb) => handlers[n] = cb,
  getAllTools: () => tools, getActiveTools: () => tools.map(t => t.name) };
process.env.PTOBENCH_PI_TOOL_SOCKET = %s;
extension(pi);
await handlers.session_start();
console.log(JSON.stringify({names: tools.map(t => t.name), active: pi.getActiveTools()}));
''' % (json.dumps(bridge.as_uri()), json.dumps(str(socket_path))))
    return subprocess.run(['node', '--experimental-strip-types', str(script)],
                          capture_output=True, text=True, timeout=20)


def test_bridge_registers_only_the_two_mode_tools(tmp_path):
    tools = importlib.import_module('modes.basic_wiki-perfetto.tools')

    class Adapter:
        def specifications(self):
            return json.loads((MODE / 'perfetto_manifest.json').read_text())['specifications']

        def call(self, name, arguments):
            return {'profile': {'event_id': 'fixture:1'}, 'name': name}

    socket_path = tmp_path / 'agent.sock'
    server = tools.ToolServer(Adapter(), socket_path, tmp_path / 'method/perfetto_calls')
    try:
        result = node_script(tmp_path, socket_path)
        assert result.returncode == 0, result.stderr
        output = json.loads(result.stdout)
        assert output['names'] == ['render_swimlane', 'perfetto_query']
        assert output['active'] == output['names']
        registration = json.loads((tmp_path / 'method/perfetto_registration.json').read_text())
        assert registration['complete'] is True
    finally:
        server.close()
