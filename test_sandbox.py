from autosci.code_execution.docker_sandbox import DockerSandbox

code = '''
import json
print("__AUTOSCI_RESULT__" + json.dumps({"ok": True, "value": 123}))
'''

r = DockerSandbox().run(code)

print("STATUS:", r.status)
print("ERROR:", r.error_message)
print("EXIT CODE:", r.exit_code)
print("STDOUT:", r.stdout)
print("STDERR:", r.stderr)
