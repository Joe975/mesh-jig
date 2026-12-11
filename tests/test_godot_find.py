"""Finding Godot when MESH_JIG_GODOT names the folder Windows unzips it into (named like the exe), and doctor saying
which Godot it would use. No Godot needed: the executables are empty files."""
from mesh_jig import cli, game_godot


def test_a_folder_named_like_the_exe_finds_the_console_build_inside(tmp_path):
    folder = tmp_path/'Godot_v4.7.2-stable_win64.exe'
    folder.mkdir()
    (folder/'Godot_v4.7.2-stable_win64.exe').write_bytes(b'')
    (folder/'Godot_v4.7.2-stable_win64_console.exe').write_bytes(b'')
    (folder/'readme.txt').write_text('')
    found = game_godot.find_godot({game_godot.GODOT_ENV: str(folder)})
    assert found == str(folder/'Godot_v4.7.2-stable_win64_console.exe')


def test_a_file_is_used_as_named_and_an_empty_folder_finds_nothing(tmp_path):
    exe = tmp_path/'godot'
    exe.write_bytes(b'')
    assert game_godot.find_godot({game_godot.GODOT_ENV: str(exe)}) == str(exe)
    assert game_godot.godot_in(tmp_path/'nothing-here') is None
    empty = tmp_path/'empty'
    empty.mkdir()
    assert game_godot.godot_in(empty) is None


def test_doctor_names_the_godot_it_would_use(tmp_path, monkeypatch, capsys):
    folder = tmp_path/'Godot_v4.7.2-stable_win64.exe'
    folder.mkdir()
    (folder/'Godot_v4.7.2-stable_win64_console.exe').write_bytes(b'')
    monkeypatch.setenv(game_godot.GODOT_ENV, str(folder))
    cli.main(['doctor'])
    assert f"Godot (game-run --runtime godot only): {folder/'Godot_v4.7.2-stable_win64_console.exe'}" in capsys.readouterr().out
    monkeypatch.setenv(game_godot.GODOT_ENV, str(tmp_path/'missing'))
    cli.main(['doctor'])
    assert 'Godot (game-run --runtime godot only): not found at' in capsys.readouterr().out
