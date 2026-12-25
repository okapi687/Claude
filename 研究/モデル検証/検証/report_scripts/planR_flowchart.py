"""互換用：本体は 論文2/planR_flowchart.py（12/10 に report_scripts/ を分けたときに移した）。
研究/カニ時計/model/hourglass_paper2.py の確かめ（update="flow"）がこの場所から `from planR_flowchart import Flow` するので残している。"""
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "論文2", "planR_flowchart.py")
_s = importlib.util.spec_from_file_location("_planR_flowchart_body", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
