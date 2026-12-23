"""Speel in de browser met en tegen de robot: python -m robot.web  (Ben biedt, de robot speelt; opties van Ben's gameserver mogen erachter)"""
import os, runpy, sys, threading
def main():
    ben = os.path.expanduser(os.environ.get('BEN_HOME', '~/ben')); src = os.path.join(ben, 'src'); sys.path[:] = [os.path.abspath(p) if p else os.getcwd() for p in sys.path]
    from .player import Player, SNEL                                    # eerst PyTorch, dan TensorFlow
    import torch; torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2)); p = Player(**SNEL)
    sys.path.insert(0, src); os.chdir(src); import game, human
    from .seat import install
    install(game, human, p, verbose=True); args = sys.argv[1:]
    if '--config' not in args: args += ['--config', CONF(src)]
    if '--zonder-browser' in args: args.remove('--zonder-browser')
    else:
        import subprocess; subprocess.Popen([sys.executable, 'appserver.py'], cwd=os.path.join(src, 'frontend')); print('\n  Open http://localhost:8080 in de browser\n')
    sys.argv = ['gameserver.py'] + args; runpy.run_path(os.path.join(src, 'gameserver.py'), run_name='__main__')
def CONF(src):
    """default.conf zonder Ben's eigen speelmotoren en met een lichtere biedzoektocht"""
    import configparser, tempfile
    c = configparser.ConfigParser(interpolation=None, strict=False); c.optionxform = str; c.read(os.path.join(src, 'config', 'default.conf'))
    for s, k, v in (('pimc', 'pimc_use_declaring', 'False'), ('pimc', 'pimc_use_defending', 'False'), ('models', 'consult_bba', 'False'), ('models', 'use_bba_rollout', 'False'), ('models', 'use_bba_to_count_aces', 'False'), ('sampling', 'sample_hands_auction', '60'), ('sampling', 'sample_boards_for_auction', '10000'), ('cardplay', 'use_suitc', 'False')): c.set(s, k, v)
    f = os.path.join(tempfile.gettempdir(), 'robot_ben.conf'); c.write(open(f, 'w')); return f
if __name__ == '__main__': main()
