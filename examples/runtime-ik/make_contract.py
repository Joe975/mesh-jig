"""Emit a portable analytic development contract; no model calls or execution."""
import json
from pathlib import Path


def contract():
    initial={'seconds':5,'dt':[1/60],'start':[0,0],'heading':0,'speed':.24,'events':[]}
    return {'version':1,'scene':None,'plane_height':0,
      'rig':{'upper_m':.47,'lower_m':.47,'hip_width_m':.46,'hip_height_m':.80,'sole_width_m':.18,
             'sole_length_m':.24,'ankle_height_m':.09,'limb_radius_m':.03,'knee_deg':[25,175]},
      'gait':{'stride_m':.4,'stance_fraction':.6,'lift_m':.15,'turn_rate_rps':.8},'fuel':30000,'grace_s':.25,'recovery_hold_s':.05,
      'limits':{'route_error_mm_max':10,'heading_error_deg_max':3,'target_error_mm_max':12,'contact_gap_mm_max':30,
          'slip_mm_max':2,'penetration_mm_max':3,'transient_penetration_mm_max':100,'reach_error_mm_max':2,
          'segment_error_mm_max':.1,'knee_violation_deg_max':.1,'pole_error_deg_max':3,'foot_speed_mps_max':3,'joint_speed_mps_max':5,
          'recovery_s_max':.25,'operations_max':15000,'support_fraction_min':.99},
      'cases':[
        {'name':'steady',**initial},
        {'name':'raised_turn',**initial,'events':[
            {'at':1.2,'speed':None,'heading':None,'patch':{'bounds':[[-4,-4],[4,8]],'delta_m':.08,'walkable':True}},
            {'at':2.2,'speed':.32,'heading':.25,'patch':None},
            {'at':3.2,'speed':0,'heading':None,'patch':None},
            {'at':3.7,'speed':.24,'heading':-.15,'patch':None}]},
        {'name':'lowered_turn_variable_dt',**initial,'dt':[1/40,1/80,1/60],'events':[
            {'at':1.2,'speed':None,'heading':None,'patch':{'bounds':[[-4,-4],[4,8]],'delta_m':-.06,'walkable':True}},
            {'at':2.2,'speed':.18,'heading':-.25,'patch':None},
            {'at':3.2,'speed':0,'heading':None,'patch':None},
            {'at':3.7,'speed':.3,'heading':.15,'patch':None}]}]}


if __name__=='__main__':
    Path(__file__).with_name('runtime.example.json').write_text(json.dumps(contract(),indent=2)+'\n')
