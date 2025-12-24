import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;

import '../app/app_shell.dart';
import '../services/beat_preset_store.dart';
import '../services/download.dart';
import '../widgets/kv_row.dart';
import '../widgets/track_player.dart';
import '../widgets/sync_compare_player.dart';

class BeatPage extends StatefulWidget {
  final PageDeps deps;
  const BeatPage({super.key, required this.deps});

  @override
  State<BeatPage> createState() => _BeatPageState();
}

class _BeatPageState extends State<BeatPage> {
  PlatformFile? _beat;
  PlatformFile? _target;

  bool _busy = false;

  bool _useJobs = true;
  String _jobStage = '';
  double _jobProgress = 0.0;
  Timer? _pollTimer;
  String? _activeJobId;

  bool _keyMatch = true;
  bool _microAlign = true;
  String _microAlignMode = 'per_beat';
  final TextEditingController _microAlignMaxShiftCtrl = TextEditingController(text: '120');

  String _demucs = 'on';
  final TextEditingController _targetLufsCtrl = TextEditingController(text: '-9.5');
  final TextEditingController _demucsModelCtrl = TextEditingController(text: 'htdemucs');
  final TextEditingController _demucsDeviceCtrl = TextEditingController(text: 'cuda');

  String _stretchBackend = 'auto';
  String _fitMode = 'repeat';
  final TextEditingController _nFftCtrl = TextEditingController(text: '2048');
  final TextEditingController _hopCtrl = TextEditingController(text: '512');

  String _scope = 'drums';

  final TextEditingController _vocalsGainCtrl = TextEditingController(text: '1.00');
  final TextEditingController _bassGainCtrl = TextEditingController(text: '1.00');
  final TextEditingController _otherGainCtrl = TextEditingController(text: '0.95');
  final TextEditingController _targetDrumsGainCtrl = TextEditingController(text: '0.00');

  final TextEditingController _drumsGainCtrl = TextEditingController(text: '1.15');
  final TextEditingController _beatVocalsGainCtrl = TextEditingController(text: '0.00');
  final TextEditingController _beatBassGainCtrl = TextEditingController(text: '1.00');
  final TextEditingController _beatOtherGainCtrl = TextEditingController(text: '1.00');

  String _mode = 'grid16';
  final TextEditingController _stepsPerBeatCtrl = TextEditingController(text: '4');
  String _guideSource = 'target_drums';

  final TextEditingController _adaptStrengthCtrl = TextEditingController(text: '0.75');
  final TextEditingController _maxEqDbCtrl = TextEditingController(text: '9.0');
  String _eqMode = 'boost_only';

  final TextEditingController _gateStrengthCtrl = TextEditingController(text: '0.85');
  final TextEditingController _densityGammaCtrl = TextEditingController(text: '1.0');
  final TextEditingController _highGateMinCtrl = TextEditingController(text: '0.20');

  final TextEditingController _envAttackMsCtrl = TextEditingController(text: '35');
  final TextEditingController _envReleaseMsCtrl = TextEditingController(text: '120');

  final TextEditingController _bandLowHzCtrl = TextEditingController(text: '140');
  final TextEditingController _bandHighHzCtrl = TextEditingController(text: '2500');

  final TextEditingController _analysisHopCtrl = TextEditingController(text: '512');

  final TextEditingController _sidechainDuckMusicCtrl = TextEditingController(text: '0.20');
  final TextEditingController _sidechainAttackCtrl = TextEditingController(text: '8');
  final TextEditingController _sidechainReleaseCtrl = TextEditingController(text: '120');
  final TextEditingController _vocalProtectCtrl = TextEditingController(text: '0.30');

  bool _saveDebug = false;

  final BeatPresetStore _store = BeatPresetStore();
  List<BeatPreset> _userPresets = [];
  String _selectedStdPreset = 'Сбалансированный';
  String? _selectedUserPreset;

  Map<String, dynamic>? _result;
  String? _outUrl;
  File? _outLocal;
  Map<String, String> _debugUrls = {};

  @override
  void initState() {
    super.initState();
    Future.microtask(_loadUserPresets);
  }

  @override
  void dispose() {
    _pollTimer?.cancel();

    _microAlignMaxShiftCtrl.dispose();

    _targetLufsCtrl.dispose();
    _demucsModelCtrl.dispose();
    _demucsDeviceCtrl.dispose();
    _nFftCtrl.dispose();
    _hopCtrl.dispose();

    _vocalsGainCtrl.dispose();
    _bassGainCtrl.dispose();
    _otherGainCtrl.dispose();
    _targetDrumsGainCtrl.dispose();

    _drumsGainCtrl.dispose();
    _beatVocalsGainCtrl.dispose();
    _beatBassGainCtrl.dispose();
    _beatOtherGainCtrl.dispose();

    _stepsPerBeatCtrl.dispose();
    _adaptStrengthCtrl.dispose();
    _maxEqDbCtrl.dispose();
    _gateStrengthCtrl.dispose();
    _densityGammaCtrl.dispose();
    _highGateMinCtrl.dispose();
    _envAttackMsCtrl.dispose();
    _envReleaseMsCtrl.dispose();
    _bandLowHzCtrl.dispose();
    _bandHighHzCtrl.dispose();
    _analysisHopCtrl.dispose();

    _sidechainDuckMusicCtrl.dispose();
    _sidechainAttackCtrl.dispose();
    _sidechainReleaseCtrl.dispose();
    _vocalProtectCtrl.dispose();

    super.dispose();
  }

  void _set(TextEditingController c, String v) => c.text = v;

  double _parseD(TextEditingController c, double def) {
    final s = c.text.trim().replaceAll(',', '.');
    return double.tryParse(s) ?? def;
  }

  int _parseI(TextEditingController c, int def) {
    final s = c.text.trim();
    return int.tryParse(s) ?? def;
  }

  double _cap(double desired, double maxW) => (desired > maxW) ? maxW : desired;

  void _resetResult() {
    _result = null;
    _outUrl = null;
    _outLocal = null;
    _debugUrls = {};
  }

  Map<String, Map<String, dynamic>> get _stdPresets => {
        'Сбалансированный': _presetBalanced(),
        'Жёсткая замена ударных': _presetHardDrums(),
        'Полная замена бита': _presetFullReplace(),
        'Диагностика только drums': _presetDebugDrumsOnly(),
      };

  Map<String, dynamic> _presetBalanced() {
    return _currentConfig()
      ..addAll({
        'scope': 'drums',
        'mode': 'grid16',
        'eq_mode': 'boost_only',
        'save_debug': 'off',
      });
  }

  Map<String, dynamic> _presetHardDrums() {
    final p = _presetBalanced();
    p['scope'] = 'drums';
    p['other_gain'] = '0.80';
    p['drums_gain'] = '1.95';
    p['target_drums_gain'] = '0.00';
    p['adapt_strength'] = '0.30';
    p['max_eq_db'] = '6.0';
    p['gate_strength'] = '0.55';
    p['density_gamma'] = '1.25';
    p['high_gate_min'] = '0.55';
    p['sidechain_duck_music'] = '0.28';
    p['save_debug'] = 'on';
    return p;
  }

  Map<String, dynamic> _presetDebugDrumsOnly() {
    final p = _presetBalanced();
    p['scope'] = 'drums';
    p['mode'] = 'basic';
    p['vocals_gain'] = '0.00';
    p['bass_gain'] = '0.00';
    p['other_gain'] = '0.00';
    p['target_drums_gain'] = '0.00';
    p['drums_gain'] = '1.60';
    p['key_match'] = 'off';
    p['micro_align'] = 'off';
    p['save_debug'] = 'on';
    return p;
  }

  Map<String, dynamic> _presetFullReplace() {
    final p = _presetBalanced();
    p['scope'] = 'full';
    p['mode'] = 'grid16';

    p['vocals_gain'] = '1.00';
    p['bass_gain'] = '0.00';
    p['other_gain'] = '0.00';
    p['target_drums_gain'] = '0.00';

    p['beat_vocals_gain'] = '0.00';
    p['beat_bass_gain'] = '1.05';
    p['beat_other_gain'] = '1.05';
    p['drums_gain'] = '1.35';

    p['key_match'] = 'on';
    p['micro_align'] = 'on';
    p['micro_align_mode'] = 'per_beat';

    p['vocal_protect'] = '0.35';
    p['eq_mode'] = 'boost_only';
    p['save_debug'] = 'on';
    return p;
  }

  Map<String, dynamic> _currentConfig() {
    return {
      'key_match': _keyMatch ? 'on' : 'off',
      'key_match_mode': 'chroma',

      'micro_align': _microAlign ? 'on' : 'off',
      'micro_align_mode': _microAlignMode,
      'micro_align_max_shift_ms': _microAlignMaxShiftCtrl.text.trim(),

      'demucs': _demucs,
      'target_lufs': _targetLufsCtrl.text.trim(),
      'demucs_model': _demucsModelCtrl.text.trim(),
      'demucs_device': _demucsDeviceCtrl.text.trim(),

      'stretch_backend': _stretchBackend,
      'fit_mode': _fitMode,
      'n_fft': _nFftCtrl.text.trim(),
      'hop_length': _hopCtrl.text.trim(),

      'scope': _scope,

      'vocals_gain': _vocalsGainCtrl.text.trim(),
      'bass_gain': _bassGainCtrl.text.trim(),
      'other_gain': _otherGainCtrl.text.trim(),
      'target_drums_gain': _targetDrumsGainCtrl.text.trim(),

      'drums_gain': _drumsGainCtrl.text.trim(),
      'beat_vocals_gain': _beatVocalsGainCtrl.text.trim(),
      'beat_bass_gain': _beatBassGainCtrl.text.trim(),
      'beat_other_gain': _beatOtherGainCtrl.text.trim(),

      'mode': _mode,
      'steps_per_beat': _stepsPerBeatCtrl.text.trim(),
      'guide_source': _guideSource,

      'adapt_strength': _adaptStrengthCtrl.text.trim(),
      'max_eq_db': _maxEqDbCtrl.text.trim(),
      'eq_mode': _eqMode,

      'gate_strength': _gateStrengthCtrl.text.trim(),
      'density_gamma': _densityGammaCtrl.text.trim(),
      'high_gate_min': _highGateMinCtrl.text.trim(),

      'env_attack_ms': _envAttackMsCtrl.text.trim(),
      'env_release_ms': _envReleaseMsCtrl.text.trim(),
      'band_low_hz': _bandLowHzCtrl.text.trim(),
      'band_high_hz': _bandHighHzCtrl.text.trim(),
      'analysis_hop_length': _analysisHopCtrl.text.trim(),

      'sidechain_duck_music': _sidechainDuckMusicCtrl.text.trim(),
      'sidechain_attack_ms': _sidechainAttackCtrl.text.trim(),
      'sidechain_release_ms': _sidechainReleaseCtrl.text.trim(),
      'vocal_protect': _vocalProtectCtrl.text.trim(),

      'save_debug': _saveDebug ? 'on' : 'off',
    };
  }

  void _applyConfig(Map<String, dynamic> cfg) {
    String s(String k, String def) => (cfg[k] ?? def).toString();
    void setIf(TextEditingController c, String k, String def) => _set(c, s(k, def));

    setState(() {
      _keyMatch = s('key_match', _keyMatch ? 'on' : 'off') == 'on';
      _microAlign = s('micro_align', _microAlign ? 'on' : 'off') == 'on';
      _microAlignMode = s('micro_align_mode', _microAlignMode);
      setIf(_microAlignMaxShiftCtrl, 'micro_align_max_shift_ms', _microAlignMaxShiftCtrl.text);

      _demucs = s('demucs', _demucs);
      setIf(_targetLufsCtrl, 'target_lufs', _targetLufsCtrl.text);
      setIf(_demucsModelCtrl, 'demucs_model', _demucsModelCtrl.text);
      setIf(_demucsDeviceCtrl, 'demucs_device', _demucsDeviceCtrl.text);

      _stretchBackend = s('stretch_backend', _stretchBackend);
      _fitMode = s('fit_mode', _fitMode);
      setIf(_nFftCtrl, 'n_fft', _nFftCtrl.text);
      setIf(_hopCtrl, 'hop_length', _hopCtrl.text);

      _scope = s('scope', _scope);

      setIf(_vocalsGainCtrl, 'vocals_gain', _vocalsGainCtrl.text);
      setIf(_bassGainCtrl, 'bass_gain', _bassGainCtrl.text);
      setIf(_otherGainCtrl, 'other_gain', _otherGainCtrl.text);
      setIf(_targetDrumsGainCtrl, 'target_drums_gain', _targetDrumsGainCtrl.text);

      setIf(_drumsGainCtrl, 'drums_gain', _drumsGainCtrl.text);
      setIf(_beatVocalsGainCtrl, 'beat_vocals_gain', _beatVocalsGainCtrl.text);
      setIf(_beatBassGainCtrl, 'beat_bass_gain', _beatBassGainCtrl.text);
      setIf(_beatOtherGainCtrl, 'beat_other_gain', _beatOtherGainCtrl.text);

      _mode = s('mode', _mode);
      setIf(_stepsPerBeatCtrl, 'steps_per_beat', _stepsPerBeatCtrl.text);
      _guideSource = s('guide_source', _guideSource);

      setIf(_adaptStrengthCtrl, 'adapt_strength', _adaptStrengthCtrl.text);
      setIf(_maxEqDbCtrl, 'max_eq_db', _maxEqDbCtrl.text);
      _eqMode = s('eq_mode', _eqMode);

      setIf(_gateStrengthCtrl, 'gate_strength', _gateStrengthCtrl.text);
      setIf(_densityGammaCtrl, 'density_gamma', _densityGammaCtrl.text);
      setIf(_highGateMinCtrl, 'high_gate_min', _highGateMinCtrl.text);

      setIf(_envAttackMsCtrl, 'env_attack_ms', _envAttackMsCtrl.text);
      setIf(_envReleaseMsCtrl, 'env_release_ms', _envReleaseMsCtrl.text);
      setIf(_bandLowHzCtrl, 'band_low_hz', _bandLowHzCtrl.text);
      setIf(_bandHighHzCtrl, 'band_high_hz', _bandHighHzCtrl.text);
      setIf(_analysisHopCtrl, 'analysis_hop_length', _analysisHopCtrl.text);

      setIf(_sidechainDuckMusicCtrl, 'sidechain_duck_music', _sidechainDuckMusicCtrl.text);
      setIf(_sidechainAttackCtrl, 'sidechain_attack_ms', _sidechainAttackCtrl.text);
      setIf(_sidechainReleaseCtrl, 'sidechain_release_ms', _sidechainReleaseCtrl.text);
      setIf(_vocalProtectCtrl, 'vocal_protect', _vocalProtectCtrl.text);

      _saveDebug = s('save_debug', _saveDebug ? 'on' : 'off') == 'on';

      _resetResult();
    });
  }

  void _applyStdPreset(String name) {
    final p = _stdPresets[name];
    if (p == null) return;
    setState(() {
      _selectedStdPreset = name;
      _selectedUserPreset = null;
    });
    _applyConfig(p);
    widget.deps.snack('Выбран пресет: $name');
  }

  Future<void> _loadUserPresets() async {
    final all = await _store.load();
    if (!mounted) return;
    setState(() => _userPresets = all);
  }

  Future<String?> _askPresetName() async {
    final c = TextEditingController();
    final out = await showDialog<String?>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Имя пресета'),
        content: TextField(
          controller: c,
          decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Название'),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, null), child: const Text('Отмена')),
          ElevatedButton(onPressed: () => Navigator.pop(ctx, c.text.trim()), child: const Text('Сохранить')),
        ],
      ),
    );
    final s = out?.trim();
    if (s == null || s.isEmpty) return null;
    return s;
  }

  Future<void> _saveCurrentAsUserPreset() async {
    final name = await _askPresetName();
    if (name == null) return;

    final p = BeatPreset(name: name, createdAt: DateTime.now(), data: _currentConfig());
    final all = await _store.upsert(p);

    if (!mounted) return;
    setState(() {
      _userPresets = all;
      _selectedUserPreset = name;
      _selectedStdPreset = '';
    });
    widget.deps.snack('Сохранено: $name');
  }

  Future<void> _deleteSelectedUserPreset() async {
    final name = _selectedUserPreset;
    if (name == null || name.isEmpty) return;
    final all = await _store.removeByName(name);
    if (!mounted) return;
    setState(() {
      _userPresets = all;
      _selectedUserPreset = null;
    });
    widget.deps.snack('Удалено: $name');
  }

  void _applyUserPreset(BeatPreset p) {
    setState(() {
      _selectedUserPreset = p.name;
      _selectedStdPreset = '';
    });
    _applyConfig(p.data);
    widget.deps.snack('Выбран пользовательский пресет: ${p.name}');
  }

  Future<void> _copyCurrentPresetJson() async {
    final txt = const JsonEncoder.withIndent('  ').convert(_currentConfig());
    await Clipboard.setData(ClipboardData(text: txt));
    if (!mounted) return;
    widget.deps.snack('JSON конфигурации скопирован');
  }

  Future<PlatformFile?> _pickAudio() async {
    final res = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['wav', 'mp3', 'm4a', 'flac', 'ogg'],
      withData: false,
    );
    if (res == null || res.files.isEmpty) return null;
    final f = res.files.first;
    if (f.path == null) return null;
    return f;
  }

  Future<void> _pickBeat() async {
    final f = await _pickAudio();
    if (f == null) return;
    setState(() {
      _beat = f;
      _resetResult();
    });
  }

  Future<void> _pickTarget() async {
    final f = await _pickAudio();
    if (f == null) return;
    setState(() {
      _target = f;
      _resetResult();
    });
  }

  Map<String, String> _parseDebugUrls(dynamic x) {
    final out = <String, String>{};
    if (x is Map) {
      for (final e in x.entries) {
        out[e.key.toString()] = e.value.toString();
      }
    }
    return out;
  }

  Future<void> _addFields(http.MultipartRequest req) async {
    req.fields['demucs'] = _demucs;
    req.fields['target_lufs'] = _parseD(_targetLufsCtrl, -9.5).toString();
    req.fields['demucs_model'] = _demucsModelCtrl.text.trim();
    req.fields['demucs_device'] = _demucsDeviceCtrl.text.trim();

    req.fields['stretch_backend'] = _stretchBackend;
    req.fields['fit_mode'] = _fitMode;
    req.fields['n_fft'] = _parseI(_nFftCtrl, 2048).toString();
    req.fields['hop_length'] = _parseI(_hopCtrl, 512).toString();

    req.fields['scope'] = _scope;

    req.fields['vocals_gain'] = _parseD(_vocalsGainCtrl, 1.0).toString();
    req.fields['bass_gain'] = _parseD(_bassGainCtrl, 1.0).toString();
    req.fields['other_gain'] = _parseD(_otherGainCtrl, 0.95).toString();
    req.fields['target_drums_gain'] = _parseD(_targetDrumsGainCtrl, 0.0).toString();

    req.fields['drums_gain'] = _parseD(_drumsGainCtrl, 1.15).toString();
    req.fields['beat_vocals_gain'] = _parseD(_beatVocalsGainCtrl, 0.0).toString();
    req.fields['beat_bass_gain'] = _parseD(_beatBassGainCtrl, 1.0).toString();
    req.fields['beat_other_gain'] = _parseD(_beatOtherGainCtrl, 1.0).toString();

    req.fields['mode'] = _mode;
    req.fields['steps_per_beat'] = _parseI(_stepsPerBeatCtrl, 4).toString();
    req.fields['guide_source'] = _guideSource;

    req.fields['adapt_strength'] = _parseD(_adaptStrengthCtrl, 0.75).toString();
    req.fields['max_eq_db'] = _parseD(_maxEqDbCtrl, 9.0).toString();
    req.fields['eq_mode'] = _eqMode;

    req.fields['gate_strength'] = _parseD(_gateStrengthCtrl, 0.85).toString();
    req.fields['density_gamma'] = _parseD(_densityGammaCtrl, 1.0).toString();
    req.fields['high_gate_min'] = _parseD(_highGateMinCtrl, 0.2).toString();

    req.fields['env_attack_ms'] = _parseD(_envAttackMsCtrl, 35).toString();
    req.fields['env_release_ms'] = _parseD(_envReleaseMsCtrl, 120).toString();

    req.fields['band_low_hz'] = _parseD(_bandLowHzCtrl, 140).toString();
    req.fields['band_high_hz'] = _parseD(_bandHighHzCtrl, 2500).toString();
    req.fields['analysis_hop_length'] = _parseI(_analysisHopCtrl, 512).toString();

    req.fields['key_match'] = _keyMatch ? 'on' : 'off';
    req.fields['key_match_mode'] = 'chroma';

    req.fields['micro_align'] = _microAlign ? 'on' : 'off';
    req.fields['micro_align_mode'] = _microAlignMode;
    req.fields['micro_align_max_shift_ms'] = _parseD(_microAlignMaxShiftCtrl, 120).toString();

    req.fields['sidechain_duck_music'] = _parseD(_sidechainDuckMusicCtrl, 0.2).toString();
    req.fields['sidechain_attack_ms'] = _parseD(_sidechainAttackCtrl, 8).toString();
    req.fields['sidechain_release_ms'] = _parseD(_sidechainReleaseCtrl, 120).toString();
    req.fields['vocal_protect'] = _parseD(_vocalProtectCtrl, 0.3).toString();

    req.fields['save_debug'] = _saveDebug ? 'on' : 'off';
  }

  Future<void> _transfer() async {
    if (_beat?.path == null) {
      widget.deps.snack('Файл beat не выбран');
      return;
    }
    if (_target?.path == null) {
      widget.deps.snack('Файл target не выбран');
      return;
    }

    final ok = await widget.deps.ensureHealth();
    if (!ok) {
      widget.deps.snack('Backend недоступен');
      return;
    }

    setState(() {
      _busy = true;
      _resetResult();
      _jobStage = '';
      _jobProgress = 0.0;
    });

    try {
      if (_useJobs) {
        final done = await _transferViaJobsFallbackToSync();
        if (!done) {
          await _transferSync();
        }
      } else {
        await _transferSync();
      }
    } catch (e) {
      widget.deps.snack('Ошибка: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _transferSync() async {
    final req = http.MultipartRequest('POST', widget.deps.u('/beat/transfer'));
    req.files.add(await http.MultipartFile.fromPath('beat', _beat!.path!));
    req.files.add(await http.MultipartFile.fromPath('target', _target!.path!));
    await _addFields(req);

    final streamed = await req.send().timeout(const Duration(minutes: 120));
    final body = await streamed.stream.bytesToString();

    if (streamed.statusCode != 200) {
      throw Exception('HTTP ${streamed.statusCode}: $body');
    }

    final obj = jsonDecode(body) as Map<String, dynamic>;
    setState(() {
      _result = obj;
      _outUrl = obj['download_audio_url']?.toString();
      _debugUrls = _parseDebugUrls(obj['debug_outputs_urls']);
    });
    widget.deps.snack('Готово');
  }

  Future<bool> _transferViaJobsFallbackToSync() async {
    try {
      final req = http.MultipartRequest('POST', widget.deps.u('/jobs/beat_transfer'));
      req.files.add(await http.MultipartFile.fromPath('beat', _beat!.path!));
      req.files.add(await http.MultipartFile.fromPath('target', _target!.path!));
      await _addFields(req);

      final streamed = await req.send().timeout(const Duration(minutes: 2));
      final body = await streamed.stream.bytesToString();
      if (streamed.statusCode != 200) {
        return false;
      }

      final obj = jsonDecode(body) as Map<String, dynamic>;
      final jobId = obj['job_id']?.toString();
      if (jobId == null || jobId.isEmpty) return false;

      setState(() {
        _activeJobId = jobId;
        _jobStage = 'queued';
        _jobProgress = 0.01;
      });

      await _pollJobUntilDone(jobId);
      return true;
    } catch (_) {
      return false;
    }
  }

  Future<void> _pollJobUntilDone(String jobId) async {
    _pollTimer?.cancel();

    final completer = Completer<void>();
    _pollTimer = Timer.periodic(const Duration(seconds: 1), (t) async {
      if (!mounted) return;
      try {
        final r = await http.get(widget.deps.u('/jobs/$jobId')).timeout(const Duration(seconds: 6));
        if (r.statusCode != 200) return;

        final obj = jsonDecode(r.body) as Map<String, dynamic>;
        final status = (obj['status'] ?? '').toString();
        final stage = (obj['stage'] ?? '').toString();
        final progress = (obj['progress'] is num) ? (obj['progress'] as num).toDouble() : 0.0;

        setState(() {
          _jobStage = stage;
          _jobProgress = progress.clamp(0.0, 1.0);
        });

        if (status == 'done') {
          t.cancel();
          setState(() {
            _result = (obj['result'] is Map) ? Map<String, dynamic>.from(obj['result'] as Map) : obj;
            _outUrl = obj['download_audio_url']?.toString();
            _debugUrls = _parseDebugUrls(obj['debug_outputs_urls']);
          });
          widget.deps.snack('Готово');
          completer.complete();
        }

        if (status == 'failed') {
          t.cancel();
          final err = (obj['error'] ?? 'unknown error').toString();
          widget.deps.snack('Ошибка job: $err');
          completer.complete();
        }
      } catch (_) {}
    });

    await completer.future;
  }

  Future<void> _downloadOut() async {
    final url = _outUrl;
    if (url == null || url.isEmpty) {
      widget.deps.snack('Нет результата');
      return;
    }
    try {
      final f = await downloadToTemp(url, 'fonkiz_beat_transfer.wav');
      setState(() => _outLocal = f);
      widget.deps.snack('Скачано локально');
    } catch (e) {
      widget.deps.snack('Не удалось скачать: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    final beatName = _beat?.name ?? 'не выбран';
    final targetName = _target?.name ?? 'не выбран';

    TrackSource? outSource() {
      if (_outLocal != null) return TrackSource.file(_outLocal!.path);
      if (_outUrl != null && _outUrl!.isNotEmpty) return TrackSource.url(_outUrl!);
      return null;
    }

    TrackSource? targetSource() {
      final p = _target?.path;
      if (p == null || p.isEmpty) return null;
      return TrackSource.file(p);
    }

    Widget box(double desired, double maxW, Widget child) => SizedBox(width: _cap(desired, maxW), child: child);

    Widget fieldsWrap(List<Widget Function(double maxW)> builders) {
      return LayoutBuilder(
        builder: (context, c) => Wrap(
          spacing: 12,
          runSpacing: 12,
          children: builders.map((b) => b(c.maxWidth)).toList(),
        ),
      );
    }

    Widget presetsCard() {
      return Card(
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            const Text('Пресеты', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),

            const Text('Стандартные', style: TextStyle(fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: _stdPresets.keys.map((name) {
                final selected = _selectedStdPreset == name;
                return ChoiceChip(
                  label: Text(name),
                  selected: selected,
                  onSelected: _busy ? null : (_) => _applyStdPreset(name),
                );
              }).toList(),
            ),

            const SizedBox(height: 12),
            const Text('Пользовательские', style: TextStyle(fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            if (_userPresets.isEmpty)
              const Text('Сохраненные пресеты отсутствуют.')
            else
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: _userPresets.map((p) {
                  final selected = _selectedUserPreset == p.name;
                  return ChoiceChip(
                    label: Text(p.name),
                    selected: selected,
                    onSelected: _busy ? null : (_) => _applyUserPreset(p),
                  );
                }).toList(),
              ),

            const SizedBox(height: 10),
            Wrap(
              spacing: 10,
              runSpacing: 10,
              children: [
                ElevatedButton(onPressed: _busy ? null : _saveCurrentAsUserPreset, child: const Text('Сохранить текущий')),
                OutlinedButton(onPressed: (_busy || _selectedUserPreset == null) ? null : _deleteSelectedUserPreset, child: const Text('Удалить выбранный')),
                OutlinedButton(onPressed: _busy ? null : _copyCurrentPresetJson, child: const Text('Копировать JSON')),
              ],
            ),
          ]),
        ),
      );
    }

    Widget jobsCard() {
      return Card(
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            const Text('Очередь задач и прогресс', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('jobs mode'),
              subtitle: const Text('При поддержке /jobs обработка идет задачей со статусом.'),
              value: _useJobs,
              onChanged: _busy ? null : (v) => setState(() => _useJobs = v),
            ),
            if (_busy && _useJobs) ...[
              const SizedBox(height: 6),
              Text('stage: $_jobStage'),
              const SizedBox(height: 6),
              LinearProgressIndicator(value: _jobProgress <= 0 ? null : _jobProgress),
              if (_activeJobId != null) ...[
                const SizedBox(height: 6),
                KvRow(k: 'job_id', v: _activeJobId!, copyable: true),
              ],
            ],
          ]),
        ),
      );
    }

    Widget headerCard() {
      final beatBpm = _result?['beat_bpm']?.toString();
      final targetBpm = _result?['target_bpm']?.toString();
      final stretchRate = _result?['stretch_rate']?.toString();
      final scopeResp = _result?['scope']?.toString();
      final grid16 = _result?['grid16'];

      return Card(
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            const Text('Перенос бита', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            KvRow(k: 'beat', v: beatName),
            KvRow(k: 'target', v: targetName),
            if (_outUrl != null) KvRow(k: 'result_audio', v: _outUrl!, copyable: true),
            if (scopeResp != null) KvRow(k: 'scope (server)', v: scopeResp),
            if (beatBpm != null) KvRow(k: 'beat_bpm', v: beatBpm),
            if (targetBpm != null) KvRow(k: 'target_bpm', v: targetBpm),
            if (stretchRate != null) KvRow(k: 'stretch_rate', v: stretchRate),
            if (grid16 is Map && grid16['enabled'] == true)
              KvRow(
                k: 'grid16.drums.gate_mean',
                v: (grid16['stems']?['drums']?['step_stats']?['gate_mean'] ?? '').toString(),
              ),
            const SizedBox(height: 10),
            Wrap(
              spacing: 10,
              runSpacing: 10,
              children: [
                ElevatedButton(onPressed: _busy ? null : _pickBeat, child: const Text('Выбрать beat')),
                ElevatedButton(onPressed: _busy ? null : _pickTarget, child: const Text('Выбрать target')),
                ElevatedButton(onPressed: _busy ? null : _transfer, child: const Text('Запустить')),
                OutlinedButton(onPressed: (_outUrl != null && !_busy) ? _downloadOut : null, child: const Text('Скачать результат')),
              ],
            ),
            if (_busy) ...[
              const SizedBox(height: 14),
              const LinearProgressIndicator(),
            ],
          ]),
        ),
      );
    }

    Widget settingsCard() {
      return Card(
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            const Text('Параметры', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
            const SizedBox(height: 10),

            fieldsWrap([
              (mw) => box(
                    260,
                    mw,
                    DropdownButtonFormField<String>(
                      value: _scope,
                      isExpanded: true,
                      items: const [
                        DropdownMenuItem(value: 'drums', child: Text('scope: drums')),
                        DropdownMenuItem(value: 'full', child: Text('scope: full')),
                      ],
                      onChanged: _busy ? null : (v) => setState(() => _scope = v ?? 'drums'),
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Что переносить'),
                    ),
                  ),
              (mw) => box(
                    220,
                    mw,
                    DropdownButtonFormField<String>(
                      value: _mode,
                      isExpanded: true,
                      items: const [
                        DropdownMenuItem(value: 'grid16', child: Text('mode: grid16')),
                        DropdownMenuItem(value: 'basic', child: Text('mode: basic')),
                      ],
                      onChanged: _busy ? null : (v) => setState(() => _mode = v ?? 'grid16'),
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Режим'),
                    ),
                  ),
              (mw) => box(
                    220,
                    mw,
                    DropdownButtonFormField<String>(
                      value: _eqMode,
                      isExpanded: true,
                      items: const [
                        DropdownMenuItem(value: 'boost_only', child: Text('eq_mode: boost_only')),
                        DropdownMenuItem(value: 'both', child: Text('eq_mode: both')),
                        DropdownMenuItem(value: 'cut_only', child: Text('eq_mode: cut_only')),
                      ],
                      onChanged: _busy ? null : (v) => setState(() => _eqMode = v ?? 'boost_only'),
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'eq_mode'),
                    ),
                  ),
            ]),

            const SizedBox(height: 10),
            fieldsWrap([
              (mw) => box(
                    220,
                    mw,
                    TextField(
                      controller: _targetLufsCtrl,
                      keyboardType: const TextInputType.numberWithOptions(decimal: true, signed: true),
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'target_lufs'),
                    ),
                  ),
              (mw) => box(
                    220,
                    mw,
                    TextField(
                      controller: _demucsModelCtrl,
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'demucs_model'),
                    ),
                  ),
              (mw) => box(
                    220,
                    mw,
                    TextField(
                      controller: _demucsDeviceCtrl,
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'demucs_device'),
                    ),
                  ),
            ]),

            const SizedBox(height: 10),
            fieldsWrap([
              (mw) => box(
                    220,
                    mw,
                    TextField(
                      controller: _drumsGainCtrl,
                      keyboardType: const TextInputType.numberWithOptions(decimal: true, signed: true),
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'drums_gain'),
                    ),
                  ),
              (mw) => box(
                    220,
                    mw,
                    TextField(
                      controller: _sidechainDuckMusicCtrl,
                      keyboardType: const TextInputType.numberWithOptions(decimal: true),
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'sidechain_duck_music'),
                    ),
                  ),
              (mw) => box(
                    220,
                    mw,
                    TextField(
                      controller: _vocalProtectCtrl,
                      keyboardType: const TextInputType.numberWithOptions(decimal: true),
                      decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'vocal_protect'),
                    ),
                  ),
            ]),

            const SizedBox(height: 8),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('key match'),
              value: _keyMatch,
              onChanged: _busy ? null : (v) => setState(() => _keyMatch = v),
            ),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('micro-align'),
              value: _microAlign,
              onChanged: _busy ? null : (v) => setState(() => _microAlign = v),
            ),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('save_debug'),
              value: _saveDebug,
              onChanged: _busy ? null : (v) => setState(() => _saveDebug = v),
            ),
          ]),
        ),
      );
    }

    Widget debugPlayersCard() {
      if (_debugUrls.isEmpty) return const SizedBox.shrink();

      final items = _debugUrls.entries.toList()..sort((a, b) => a.key.compareTo(b.key));
      return Card(
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            const Text('Debug дорожки', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            for (final e in items) ...[
              KvRow(k: e.key, v: e.value, copyable: true),
              TrackPlayer(title: e.key, source: TrackSource.url(e.value)),
              const SizedBox(height: 8),
            ],
          ]),
        ),
      );
    }

    Widget resultJsonCard() {
      if (_result == null) return const SizedBox.shrink();
      return Card(
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: SelectableText(const JsonEncoder.withIndent('  ').convert(_result)),
          ),
        ),
      );
    }

    return ListView(
      padding: const EdgeInsets.all(12),
      children: [
        presetsCard(),
        const SizedBox(height: 12),
        jobsCard(),
        const SizedBox(height: 12),
        headerCard(),
        const SizedBox(height: 12),
        SyncComparePlayer(
          title: 'Сравнение',
          a: targetSource(),
          b: outSource(),
          aLabel: 'Target',
          bLabel: 'Result',
        ),
        const SizedBox(height: 12),
        settingsCard(),
        const SizedBox(height: 12),
        TrackPlayer(title: 'Результат', source: outSource()),
        const SizedBox(height: 12),
        debugPlayersCard(),
        const SizedBox(height: 12),
        resultJsonCard(),
      ],
    );
  }
}