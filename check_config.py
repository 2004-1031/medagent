import os
import re
from pathlib import Path

config_file = Path('ehr_agent_tools/config.py')
content = open(config_file, 'r', encoding='utf-8').read()

match = re.search(r'"OPENAI_API_KEY":\s*"([^"]+)"', content)
config_key = match.group(1) if match else 'Not found'

env_key = os.getenv('OPENAI_API_KEY', 'Not set')

print(f"Config API Key: {config_key[:30]}...")
print(f"Env API Key: {env_key[:30] if env_key != 'Not set' else 'Not set'}...")
print(f"\nUsing: {env_key if env_key != 'Not set' else config_key}")
