"""Run with `vitis -s scripts/build_firmware.py` after `make board firmware-data`.

Uses the installed Vitis 2026.1 Python client (not the retired XSCT project API).
"""
from pathlib import Path
import re
import shutil
import subprocess
import vitis
root=Path(__file__).resolve().parents[1]
xsa=root/'build/zedboard/ecg_zedboard.xsa'
header=root/'build/generated/model_data.h'
if not xsa.exists() or not header.exists():
    raise RuntimeError('First build the board XSA and run make firmware-data')
workspace=root/'build/vitis'
app_src=workspace/'ecg_replay/src'
app_build=workspace/'ecg_replay/build'

def sync_application_sources():
    for source in (root/'software/ps/main.c', root/'software/common/protocol.c',
                   root/'software/common/protocol.h', root/'software/common/preprocess.c',
                   root/'software/common/preprocess.h', header):
        shutil.copy2(source, app_src/source.name)
    user_config=app_src/'UserConfig.cmake'
    config_text=user_config.read_text()
    if 'set(USER_COMPILE_OPTIMIZATION_OTHER_FLAGS "-ffp-contract=off")' not in config_text:
        config_text, replacements = re.subn(
            r'set\(USER_COMPILE_OPTIMIZATION_OTHER_FLAGS\s*\)',
            'set(USER_COMPILE_OPTIMIZATION_OTHER_FLAGS "-ffp-contract=off")',
            config_text,
            count=1,
        )
        if replacements != 1:
            raise RuntimeError(f'Could not set deterministic C compile flags in {user_config}')
        user_config.write_text(config_text)

if workspace.exists():
    if not (app_src/'CMakeLists.txt').is_file() or not app_build.is_dir():
        raise RuntimeError(f'Incomplete Vitis workspace exists at {workspace}; remove it and retry')
    print('Refreshing application sources and rebuilding against the existing BSP', flush=True)
    sync_application_sources()
    subprocess.run(['cmake','--build',str(app_build),'--parallel','4'],check=True)
    elf=app_build/'ecg_replay.elf'
    if not elf.is_file():
        raise RuntimeError(f'Vitis application build did not produce {elf}')
    print(f'Firmware ELF: {elf}', flush=True)
    raise SystemExit(0)

print(f'Creating Vitis workspace at {workspace}', flush=True)
client=vitis.create_client(workspace=str(workspace))
print('Creating ZedBoard standalone platform from XSA', flush=True)
platform=client.create_platform_component(name='ecg_platform',hw_design=str(xsa),
    os='standalone',cpu='ps7_cortexa9_0',domain_name='standalone_ps7_cortexa9_0')
print('Building platform and BSP', flush=True)
platform.build()
xpfm=workspace/'ecg_platform/export/ecg_platform/ecg_platform.xpfm'
app=client.create_app_component(name='ecg_replay',platform=str(xpfm),
    domain='standalone_ps7_cortexa9_0',template='empty_application')
print('Importing firmware, protocol, preprocessing, and model weights', flush=True)
app.import_files(from_loc=str(root/'software/ps'),dest_dir_in_cmp='src')
app.import_files(from_loc=str(root/'software/common'),dest_dir_in_cmp='src')
app.import_files(from_loc=str(header.parent),files=['model_data.h'],dest_dir_in_cmp='src')
app.append_app_config(key='USER_LINK_LIBRARIES',values=['m'])
app.set_app_config(key='USER_COMPILE_OPTIMIZATION_LEVEL',values='-O2')
# Keep the C preprocessing arithmetic aligned with the golden Python path by
# disabling compiler contraction into fused multiply-add instructions.
sync_application_sources()
print('Building Cortex-A9 firmware', flush=True)
app.build()
elfs=list((workspace/'ecg_replay/build').rglob('ecg_replay.elf'))
build_log=workspace/'ecg_replay/build/build.log'
if not elfs or (build_log.exists() and 'Application Building Failed' in build_log.read_text(errors='replace')):
    raise RuntimeError(f'Vitis did not produce a successful ecg_replay.elf; inspect {build_log}')
print(f'Firmware ELF: {elfs[0]}', flush=True)
vitis.dispose()
