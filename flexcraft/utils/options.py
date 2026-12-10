"""Utilities for option parsing scripts."""

import argparse
import yaml
import os

class OptionType:
  def __init__(self, default, parser=None, **kwargs):
    self.default = default
    self.type = parser or type(self.default)
    self.kwargs = kwargs

def option_parser(description, **kwargs):
  parser = argparse.ArgumentParser(description=description)

  for name in kwargs:
    default = kwargs[name]
    dtype = type(default)
    argparse_kwargs = {}
    if isinstance(default, OptionType):
      dtype = default.type
      argparse_kwargs = default.kwargs
      default = default.default
    elif isinstance(default, tuple):
      default, dtype = default
    parser.add_argument(
      f"--{name}", default=default,
      type=dtype, required=False,
      **argparse_kwargs
    )
  return parser

def parse_options(description, **kwargs):
  parser = option_parser(description, **kwargs)
  args = parser.parse_args()

  # Read settings from a user supplied settings
  if "yaml_path" in args and getattr(args, "yaml_path") not in ["none", None]:
      yaml_flags = parse_yaml(args.yaml_path)

      if yaml_flags is not None:
          # Check for unsupported settings
          mismatch = [k for k in yaml_flags if k not in args]
          if len(mismatch) > 0:
                raise KeyError(f"Found an unexpected setting in supplied yaml: {mismatch}")

          # Go through settings, compare type compat and set
          for setting, value in yaml_flags.items():
            default = type(getattr(args, setting))
            # Check the default type and that they match
            if default == type(value):
                setattr(args, setting, value)
            else:
                raise TypeError(f"Mismatched types for {setting} - expected {default} object, got {type(value)}")

      else:
          print("YAML file was supplied but empty. Is this on purpose?")

  dump_settings(args)
  return args

def parse_yaml(path: str):
    """
    Handle yaml file input for option parsing.

    """
    with open(path, 'r') as f:
        yaml_flags= yaml.load(f, Loader=yaml.SafeLoader)
    return yaml_flags

def dump_settings(args):
    """
    Write the used settings to a yaml file for book keeping.
    The output path of the run is used.
    """
    print(f"Dumping settings to {args.out_path}/parameters.yaml")
    os.makedirs(f"{args.out_path}", exist_ok=True)
    with open(f"{args.out_path}/parameters.yaml", "w") as f:
        yaml.dump(vars(args), f)
