"""Inference-time configs for gen_pool.py.
  base       : official PhysRVG inference (16 steps, guidance_scale=5 with do_cfg=False, official negative prompt) = the baseline
  cfg5       : baseline with classifier-free guidance on
  engine_s60 : physics-engine guidance (simulate-then-render), guided for the first 60% of the denoising steps
  safe_rl    : anchored test-time RL on top of engine_s60 (per sample, LoRA only, no GT future)
  safe_bon   : safe_rl with lr=0 (best-of-N control with the same candidate budget, no learning)
Per-dataset engine settings: 'side' = pymunk 2D side view, 'floor' = MuJoCo 3D on the floor plane from Depth-Anything-3,
'agents' = floor plane with self-propelled objects."""
NEG = '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'

CFGS = {'base': {'steps': 16, 'gs': 5, 'do_cfg': False},
 'cfg5': {'steps': 16, 'gs': 5, 'do_cfg': True},
 'engine_s60': {'steps': 16,
                'guide': {'src': 'engine',
                          'stop': 0.6,
                          'swept': True,
                          'h': 44,
                          'per_dataset': {'PhysBench': {'regime': 'side'},
                                          'ComPhy': {'regime': 'floor', 'engine_kw': {'mu_fixed': 0.3}},
                                          'Physion++': {'regime': 'floor', 'engine_kw': {'mu_fixed': 0.1}},
                                          'DynSuperCLEVR': {'regime': 'agents', 'engine_kw': {'e_pair': 0.0}}}}},
 'safe_rl': {'steps': 16,
             'guide': {'src': 'engine',
                       'stop': 0.6,
                       'swept': True,
                       'h': 44,
                       'safe': {'rounds': 3, 'K': 3, 'lr': 5e-05},
                       'per_dataset': {'PhysBench': {'regime': 'side'},
                                       'ComPhy': {'regime': 'floor', 'engine_kw': {'mu_fixed': 0.3}},
                                       'Physion++': {'regime': 'floor', 'engine_kw': {'mu_fixed': 0.1}},
                                       'DynSuperCLEVR': {'regime': 'agents', 'engine_kw': {'e_pair': 0.0}}}}},
 'safe_bon': {'steps': 16,
              'guide': {'src': 'engine',
                        'stop': 0.6,
                        'swept': True,
                        'h': 44,
                        'safe': {'rounds': 3, 'K': 3, 'lr': 0.0},
                        'per_dataset': {'PhysBench': {'regime': 'side'},
                                        'ComPhy': {'regime': 'floor', 'engine_kw': {'mu_fixed': 0.3}},
                                        'Physion++': {'regime': 'floor', 'engine_kw': {'mu_fixed': 0.1}},
                                        'DynSuperCLEVR': {'regime': 'agents', 'engine_kw': {'e_pair': 0.0}}}}}}
