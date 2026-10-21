"""Run with `vitis -s scripts/build_firmware.py` after `make board firmware-data`.

Uses the installed Vitis 2026.1 Python client (not the retired XSCT project API).
"""
from pathlib import Path
import vitis
root=Path(__file__).resolve().parents[1]
xsa=root/'build/zedboard/ecg_zedboard.xsa'
header=root/'build/generated/model_data.h'
if not xsa.exists() or not header.exists():
    raise RuntimeError('First build the board XSA and run make firmware-data')
workspace=root/'build/vitis'
if workspace.exists():
    raise RuntimeError('Workspace exists: inspect/reuse it in Vitis or choose a new directory; not overwriting')
client=vitis.create_client(workspace=str(workspace))
platform=client.create_platform_component(name='ecg_platform',hw_design=str(xsa),
    os='standalone',cpu='ps7_cortexa9_0',domain_name='standalone_ps7_cortexa9_0')
platform.build()
xpfm=workspace/'ecg_platform/export/ecg_platform/ecg_platform.xpfm'
app=client.create_app_component(name='ecg_replay',platform=str(xpfm),
    domain='standalone_ps7_cortexa9_0',template='empty')
app.import_files(from_loc=str(root/'software/ps'),dest_dir_in_cmp='src')
app.import_files(from_loc=str(root/'software/common'),dest_dir_in_cmp='src')
app.import_files(from_loc=str(header.parent),files=['model_data.h'],dest_dir_in_cmp='src')
app.append_app_config(key='USER_LINK_LIBRARIES',values=['m'])
app.set_app_config(key='USER_COMPILE_OPTIMIZATION_LEVEL',values='-O2')
app.set_app_config(key='USER_COMPILE_OPTIONS',values=' -ffp-contract=off')
app.build()
vitis.dispose()
