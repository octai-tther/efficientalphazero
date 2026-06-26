"""B6: CLI bool overrides. A plain `type=bool` made `--use_dirichlet False`
truthy; BooleanOptionalAction (--flag/--no-flag) fixes it while keeping
"not passed" => None (so the override loop skips it)."""
from main import build_parser


def test_bool_flag_not_passed_is_none():
    parser, config_args = build_parser()
    assert "use_dirichlet" in config_args
    assert parser.parse_args([]).use_dirichlet is None


def test_bool_flag_true_and_false():
    parser, _ = build_parser()
    assert parser.parse_args(["--use_dirichlet"]).use_dirichlet is True
    assert parser.parse_args(["--no-use_dirichlet"]).use_dirichlet is False


def test_numeric_override_parses_and_defaults_none():
    parser, _ = build_parser()
    assert parser.parse_args(["--num_simulations", "7"]).num_simulations == 7
    assert parser.parse_args([]).num_simulations is None
