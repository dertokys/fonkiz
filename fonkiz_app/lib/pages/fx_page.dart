import 'dart:convert';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import '../app/app_shell.dart';
import '../services/download.dart';
import '../widgets/kv_row.dart';
import '../widgets/track_player.dart';

class FxPage extends StatefulWidget {
  final PageDeps deps;
  const FxPage({super.key, required this.deps});

  @override
  State<FxPage> createState() => _FxPageState();
}

class _FxPageState extends State<FxPage> {
  PlatformFile? _input;

  bool _busy = false;
  bool _advanced = false;

  String _tempoMode = 'none';
  String _toneMode = 'none';
  String _reverbMode = 'off';

  final TextEditingController _targetLufsCtrl = TextEditingController(text: '-9.5');

  final TextEditingController _speedCtrl = TextEditingController(text: '');
  final TextEditingController _pitchCtrl = TextEditingController(text: '');

  final TextEditingController _lowpassCtrl = TextEditingController(text: '');
  final TextEditingController _highpassCtrl = TextEditingController(text: '');

  final TextEditingController _wowDepthCtrl = TextEditingController(text: '');
  final TextEditingController _wowRateCtrl = TextEditingController(text: '');

  final TextEditingController _widenCtrl = TextEditingController(text: '');
  final TextEditingController _satDriveCtrl = TextEditingController(text: '');

  final TextEditingController _reverbWetCtrl = TextEditingController(text: '');
  final TextEditingController _reverbDecayCtrl = TextEditingController(text: '');
  final TextEditingController _reverbPredelayCtrl = TextEditingController(text: '');
  final TextEditingController _reverbToneCtrl = TextEditingController(text: '');

  Map<String, dynamic>? _result;
  String? _outUrl;
  File? _outLocal;

  @override
  void dispose() {
    _targetLufsCtrl.dispose();

    _speedCtrl.dispose();
    _pitchCtrl.dispose();

    _lowpassCtrl.dispose();
    _highpassCtrl.dispose();

    _wowDepthCtrl.dispose();
    _wowRateCtrl.dispose();

    _widenCtrl.dispose();
    _satDriveCtrl.dispose();

    _reverbWetCtrl.dispose();
    _reverbDecayCtrl.dispose();
    _reverbPredelayCtrl.dispose();
    _reverbToneCtrl.dispose();

    super.dispose();
  }

  double? _tryD(String s) {
    final t = s.trim().replaceAll(',', '.');
    if (t.isEmpty) return null;
    return double.tryParse(t);
  }

  Future<void> _pick() async {
    final res = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['wav', 'mp3', 'm4a', 'flac', 'ogg'],
      withData: false,
    );
    if (res == null || res.files.isEmpty) return;
    final f = res.files.first;
    if (f.path == null) {
      widget.deps.snack('Файл без пути');
      return;
    }
    setState(() {
      _input = f;
      _result = null;
      _outUrl = null;
      _outLocal = null;
    });
  }

  TrackSource? _inSource() {
    final p = _input?.path;
    if (p == null || p.isEmpty) return null;
    return TrackSource.file(p);
  }

  TrackSource? _outSource() {
    if (_outLocal != null) return TrackSource.file(_outLocal!.path);
    if (_outUrl != null && _outUrl!.isNotEmpty) return TrackSource.url(_outUrl!);
    return null;
  }

  List<Map<String, dynamic>> _buildEffectsChain() {
    double speed = 1.0;
    double pitch = 0.0;

    switch (_tempoMode) {
      case 'slowed':
        speed = 0.88;
        pitch = -1.0;
        break;
      case 'very_slowed':
        speed = 0.78;
        pitch = -2.0;
        break;
      case 'speed_up':
        speed = 1.12;
        pitch = 0.0;
        break;
      case 'very_speed_up':
        speed = 1.20;
        pitch = 0.0;
        break;
      case 'nightcore':
        speed = 1.18;
        pitch = 3.0;
        break;
      case 'none':
      default:
        speed = 1.0;
        pitch = 0.0;
        break;
    }

    double? lowpass;
    double? highpass;
    double wowDepth = 0.0;
    double wowRate = 0.0;
    double widen = 0.0;
    double drive = 1.0;

    if (_toneMode == 'romantic') {
      lowpass = 12000.0;
      highpass = 35.0;
      wowDepth = 3.0;
      wowRate = 0.25;
      widen = 0.22;
      drive = 1.08;
    }
    if (_toneMode == 'very_romantic') {
      lowpass = 10500.0;
      highpass = 40.0;
      wowDepth = 4.0;
      wowRate = 0.22;
      widen = 0.32;
      drive = 1.14;
    }

    bool reverbOn = false;
    double wet = 0.0;
    double decay = 2.0;
    double predelay = 14.0;
    double tone = 0.55;

    if (_reverbMode == 'reverb') {
      reverbOn = true;
      wet = 0.1;
      decay = 0.5;
      predelay = 0.2;
      tone = 0.3;
    }
    if (_reverbMode == 'very_reverb') {
      reverbOn = true;
      wet = 0.1*2;
      decay = 0.5*2;
      predelay = 0.2*2;
      tone = 0.3*2;
    }

    if (_advanced) {
      final sp = _tryD(_speedCtrl.text);
      final ps = _tryD(_pitchCtrl.text);
      if (sp != null) speed = sp;
      if (ps != null) pitch = ps;

      final lp = _tryD(_lowpassCtrl.text);
      final hp = _tryD(_highpassCtrl.text);
      if (lp != null) lowpass = lp;
      if (hp != null) highpass = hp;

      final wd = _tryD(_wowDepthCtrl.text);
      final wr = _tryD(_wowRateCtrl.text);
      if (wd != null) wowDepth = wd;
      if (wr != null) wowRate = wr;

      final wi = _tryD(_widenCtrl.text);
      if (wi != null) widen = wi;

      final dr = _tryD(_satDriveCtrl.text);
      if (dr != null) drive = dr;

      final rw = _tryD(_reverbWetCtrl.text);
      final rd = _tryD(_reverbDecayCtrl.text);
      final rp = _tryD(_reverbPredelayCtrl.text);
      final rt = _tryD(_reverbToneCtrl.text);
      if (rw != null) {
        reverbOn = true;
        wet = rw;
      }
      if (rd != null) {
        reverbOn = true;
        decay = rd;
      }
      if (rp != null) {
        reverbOn = true;
        predelay = rp;
      }
      if (rt != null) {
        reverbOn = true;
        tone = rt;
      }
    }

    final chain = <Map<String, dynamic>>[];

    if ((speed - 1.0).abs() > 1e-6) chain.add({'name': 'speed', 'rate': speed});
    if (pitch.abs() > 1e-6) chain.add({'name': 'pitch', 'steps': pitch});

    if (lowpass != null || highpass != null) {
      chain.add({'name': 'eq', 'lowpass_hz': lowpass, 'highpass_hz': highpass});
    }

    if (wowDepth > 0 && wowRate > 0) {
      chain.add({'name': 'wow', 'depth_ms': wowDepth, 'rate_hz': wowRate});
    }

    if (widen > 0) chain.add({'name': 'widen', 'amount': widen});
    if (drive > 1.001) chain.add({'name': 'saturation', 'drive': drive});

    if (reverbOn && wet > 0.0) {
      chain.add({'name': 'reverb', 'wet': wet, 'decay_s': decay, 'predelay_ms': predelay, 'tone': tone});
    }

    return chain;
  }

  Future<void> _run() async {
    final f = _input;
    if (f == null || f.path == null) {
      widget.deps.snack('Сначала выбери трек');
      return;
    }

    final ok = await widget.deps.ensureHealth();
    if (!ok) {
      widget.deps.snack('Backend недоступен');
      return;
    }

    setState(() {
      _busy = true;
      _result = null;
      _outUrl = null;
      _outLocal = null;
    });

    try {
      final req = http.MultipartRequest('POST', widget.deps.u('/fx/transform'));
      req.files.add(await http.MultipartFile.fromPath('file', f.path!));

      final chain = _buildEffectsChain();
      req.fields['effects_json'] = jsonEncode(chain);

      final lufs = _tryD(_targetLufsCtrl.text) ?? -9.5;
      req.fields['target_lufs'] = lufs.toString();

      final streamed = await req.send().timeout(const Duration(minutes: 60));
      final body = await streamed.stream.bytesToString();
      if (streamed.statusCode != 200) {
        throw Exception('HTTP ${streamed.statusCode}: $body');
      }

      final obj = jsonDecode(body) as Map<String, dynamic>;
      setState(() {
        _result = obj;
        _outUrl = obj['download_audio_url']?.toString();
      });

      widget.deps.snack('Готово');
    } catch (e) {
      widget.deps.snack('Ошибка: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _download() async {
    final url = _outUrl;
    if (url == null || url.isEmpty) {
      widget.deps.snack('Нет результата');
      return;
    }
    try {
      final f = await downloadToTemp(url, 'fonkiz_fx.wav');
      setState(() => _outLocal = f);
      widget.deps.snack('Скачано локально');
    } catch (e) {
      widget.deps.snack('Не удалось скачать: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    final name = _input?.name ?? 'не выбран';

    Widget groupTitle(String t) => Padding(
          padding: const EdgeInsets.only(top: 10, bottom: 6),
          child: Text(t, style: const TextStyle(fontWeight: FontWeight.w700)),
        );

    Widget chipsSingle(String value, List<(String, String)> items, void Function(String v) setV) {
      return Wrap(
        spacing: 8,
        runSpacing: 8,
        children: items.map((it) {
          final k = it.$1;
          final label = it.$2;
          final selected = value == k;
          return ChoiceChip(
            label: Text(label),
            selected: selected,
            onSelected: _busy ? null : (_) => setState(() => setV(k)),
          );
        }).toList(),
      );
    }

    return ListView(
      padding: const EdgeInsets.all(12),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              const Text('Эффекты', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
              const SizedBox(height: 8),
              KvRow(k: 'трек', v: name),
              const SizedBox(height: 10),
              Wrap(
                spacing: 10,
                runSpacing: 10,
                children: [
                  ElevatedButton(onPressed: _busy ? null : _pick, child: const Text('Выбрать трек')),
                  ElevatedButton(onPressed: _busy ? null : _run, child: const Text('Применить')),
                  OutlinedButton(onPressed: (_outUrl != null && !_busy) ? _download : null, child: const Text('Скачать результат')),
                ],
              ),
              if (_busy) ...[
                const SizedBox(height: 12),
                const LinearProgressIndicator(),
              ],
              const SizedBox(height: 12),
              TextField(
                controller: _targetLufsCtrl,
                keyboardType: const TextInputType.numberWithOptions(decimal: true, signed: true),
                decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'target_lufs'),
              ),

              groupTitle('Темп / питч'),
              chipsSingle(_tempoMode, const [
                ('none', 'нет'),
                ('slowed', 'slowed'),
                ('very_slowed', 'очень slowed'),
                ('speed_up', 'speed up'),
                ('very_speed_up', 'очень speed up'),
                ('nightcore', 'nightcore'),
              ], (v) => _tempoMode = v),

              groupTitle('Тон'),
              chipsSingle(_toneMode, const [
                ('none', 'нет'),
                ('romantic', 'романтичный'),
                ('very_romantic', 'очень романтичный'),
              ], (v) => _toneMode = v),

              groupTitle('Reverb'),
              chipsSingle(_reverbMode, const [
                ('off', 'выкл'),
                ('reverb', 'reverb'),
                ('very_reverb', 'очень reverb'),
              ], (v) => _reverbMode = v),

              const SizedBox(height: 6),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text('Расширенные настройки'),
                value: _advanced,
                onChanged: _busy ? null : (v) => setState(() => _advanced = v),
              ),
              if (_advanced) ...[
                const SizedBox(height: 8),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _speedCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'speed (rate)'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _pitchCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true, signed: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'pitch (steps)'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _lowpassCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'lowpass_hz'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _highpassCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'highpass_hz'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _wowDepthCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'wow depth_ms'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _wowRateCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'wow rate_hz'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _widenCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'widen 0..1'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _satDriveCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'saturation drive'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _reverbWetCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'reverb wet'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _reverbDecayCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'reverb decay_s'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _reverbPredelayCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'reverb predelay_ms'),
                      ),
                    ),
                    SizedBox(
                      width: 180,
                      child: TextField(
                        controller: _reverbToneCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'reverb tone 0..1'),
                      ),
                    ),
                  ],
                ),
              ],
              if (_outUrl != null) ...[
                const SizedBox(height: 10),
                KvRow(k: 'result_audio', v: _outUrl!, copyable: true),
              ],
            ]),
          ),
        ),
        const SizedBox(height: 12),
        TrackPlayer(title: 'Оригинал', source: _inSource()),
        const SizedBox(height: 8),
        TrackPlayer(title: 'Результат', source: _outSource()),
        const SizedBox(height: 12),
        if (_result != null)
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: SelectableText(const JsonEncoder.withIndent('  ').convert(_result)),
              ),
            ),
          ),
      ],
    );
  }
}