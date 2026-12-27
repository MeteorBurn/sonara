# Third-party material

## phonometry

`sonara/src/feature/sharpness.rs` and `sonara/src/feature/roughness.rs` are ported from
[phonometry](https://github.com/jmrplens/phonometry) 4.1.0.

```text
MIT License

Copyright (c) 2020-2026 José Manuel Requena Plens

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Hound

`vendor/hound-3.5.1` is a modified copy of [Hound](https://github.com/ruuda/hound) 3.5.1, the WAV
reader by Ruud van Asseldonk. One thing is changed: the reader skips the pad byte after an unknown
RIFF chunk of odd length. It is compiled into the library.

Licence: [Apache License 2.0](vendor/hound-3.5.1/license).
