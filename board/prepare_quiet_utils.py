"""Suppress only the four informational prints suppressed in the timing experiment."""
import argparse
import re
from pathlib import Path


def quiet_source(source):
    patterns = [(r'printf\("finish\\n"\);', 2),
                (r'printf\("convert image use cpu\\n"\);', 1),
                (r'printf\("scale=%f dst_box=.*?;', 1)]
    for pattern, expected in patterns:
        source, count = re.subn(pattern, '(void)0; /* informational logging omitted for timing */', source, flags=re.S)
        if count != expected:
            raise ValueError('External image_utils.c differs from the inspected source; review the logging patch')
    return source


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    a.output.write_text(quiet_source(a.source.read_text(encoding='utf-8')), encoding='utf-8')
