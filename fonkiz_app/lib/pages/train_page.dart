import 'dart:convert';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import '../app/app_shell.dart';
import '../widgets/kv_row.dart';

class TrainPage extends StatefulWidget {
  final PageDeps deps;
  const TrainPage({super.key, required this.deps});

  @override
  State<TrainPage> createState() => _TrainPageState();
}

class _TrainPageState extends State<TrainPage> {
  File? _orig;
  File? _targ;

  String _origName = 'не выбран';
  String _targName = 'не выбран';

  String _style = 'classic';
  final TextEditingController _pairParamsCtrl = TextEditingController();

  final TextEditingController _epochsCtrl = TextEditingController(text: '40');
  final TextEditingController _lrCtrl = TextEditingController(text: '0.001');
  final TextEditingController _batchCtrl = TextEditingController(text: '32');

  bool _adding = false;
  bool _training = false;
  bool _predicting = false;

  Map<String, dynamic>? _status;
  String _msg = '';

  File? _predictFile;
  String _predictName = 'не выбран';
  Map<String, dynamic>? _predictResult;

  @override
  void initState() {
    super.initState();
    Future.microtask(_refreshStatus);
  }

  @override
  void dispose() {
    _pairParamsCtrl.dispose();
    _epochsCtrl.dispose();
    _lrCtrl.dispose();
    _batchCtrl.dispose();
    super.dispose();
  }

  Future<File?> _pickAsFile() async {
    final res = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['wav', 'mp3', 'm4a', 'flac', 'ogg'],
      withData: false,
    );
    if (res == null || res.files.isEmpty) return null;
    final f = res.files.first;
    if (f.path == null) return null;
    return File(f.path!);
  }

  Future<void> _pickOrig() async {
    final f = await _pickAsFile();
    if (f == null) return;
    setState(() {
      _orig = f;
      _origName = f.path.split(Platform.pathSeparator).last;
    });
  }

  Future<void> _pickTarg() async {
    final f = await _pickAsFile();
    if (f == null) return;
    setState(() {
      _targ = f;
      _targName = f.path.split(Platform.pathSeparator).last;
    });
  }

  String _normalizedParamsJson() {
    final s = _pairParamsCtrl.text.trim();
    if (s.isEmpty) return '';
    try {
      final obj = jsonDecode(s);
      if (obj is Map<String, dynamic>) return jsonEncode(obj);
      if (obj is Map) {
        final m = <String, dynamic>{};
        for (final e in obj.entries) {
          m[e.key.toString()] = e.value;
        }
        return jsonEncode(m);
      }
      return '';
    } catch (_) {
      return '';
    }
  }

  Future<void> _refreshStatus() async {
    final ok = await widget.deps.ensureHealth();
    if (!ok) {
      setState(() => _status = {'ok': false, 'error': 'Backend недоступен'});
      return;
    }

    try {
      final r = await http.get(widget.deps.u('/train/status')).timeout(const Duration(seconds: 10));
      if (r.statusCode != 200) {
        setState(() => _status = {'ok': false, 'http': r.statusCode, 'body': r.body});
        return;
      }
      setState(() => _status = jsonDecode(r.body) as Map<String, dynamic>);
    } catch (e) {
      setState(() => _status = {'ok': false, 'error': '$e'});
    }
  }

  Future<void> _addPair() async {
    final o = _orig;
    final t = _targ;
    if (o == null || t == null) {
      widget.deps.snack('Выбери original и target');
      return;
    }

    final ok = await widget.deps.ensureHealth();
    if (!ok) {
      widget.deps.snack('Backend недоступен');
      return;
    }

    setState(() {
      _adding = true;
      _msg = '';
    });

    try {
      final req = http.MultipartRequest('POST', widget.deps.u('/train/add_pair'));
      req.files.add(await http.MultipartFile.fromPath('original', o.path));
      req.files.add(await http.MultipartFile.fromPath('target', t.path));
      req.fields['style'] = _style;

      final pj = _normalizedParamsJson();
      if (pj.isNotEmpty) req.fields['params_json'] = pj;

      final streamed = await req.send().timeout(const Duration(minutes: 60));
      final body = await streamed.stream.bytesToString();

      if (streamed.statusCode != 200) {
        throw Exception('HTTP ${streamed.statusCode}: $body');
      }

      final obj = jsonDecode(body) as Map<String, dynamic>;
      setState(() => _msg = 'Добавлено: pair_id=${obj['pair_id']}');
      await _refreshStatus();
    } catch (e) {
      setState(() => _msg = 'Ошибка: $e');
    } finally {
      if (mounted) setState(() => _adding = false);
    }
  }

  Future<void> _trainModel() async {
    final ok = await widget.deps.ensureHealth();
    if (!ok) {
      widget.deps.snack('Backend недоступен');
      return;
    }

    setState(() {
      _training = true;
      _msg = '';
    });

    try {
      final body = {
        'epochs': _epochsCtrl.text.trim(),
        'lr': _lrCtrl.text.trim(),
        'batch_size': _batchCtrl.text.trim(),
        'resume': 'on',
      };

      final r = await http
          .post(
            widget.deps.u('/train/train_model'),
            headers: {'Content-Type': 'application/x-www-form-urlencoded'},
            body: body,
          )
          .timeout(const Duration(minutes: 240));

      if (r.statusCode != 200) {
        throw Exception('HTTP ${r.statusCode}: ${r.body}');
      }

      setState(() => _msg = 'Готово: ${r.body}');
      await _refreshStatus();
    } catch (e) {
      setState(() => _msg = 'Ошибка: $e');
    } finally {
      if (mounted) setState(() => _training = false);
    }
  }

  Future<void> _pickPredict() async {
    final f = await _pickAsFile();
    if (f == null) return;
    setState(() {
      _predictFile = f;
      _predictName = f.path.split(Platform.pathSeparator).last;
      _predictResult = null;
    });
  }

  Future<void> _predict() async {
    final f = _predictFile;
    if (f == null) {
      widget.deps.snack('Выбери файл для предсказания');
      return;
    }

    final ok = await widget.deps.ensureHealth();
    if (!ok) {
      widget.deps.snack('Backend недоступен');
      return;
    }

    setState(() {
      _predicting = true;
      _predictResult = null;
    });

    try {
      final req = http.MultipartRequest('POST', widget.deps.u('/train/predict'));
      req.files.add(await http.MultipartFile.fromPath('file', f.path));

      final streamed = await req.send().timeout(const Duration(minutes: 60));
      final body = await streamed.stream.bytesToString();

      if (streamed.statusCode != 200) {
        throw Exception('HTTP ${streamed.statusCode}: $body');
      }

      setState(() => _predictResult = jsonDecode(body) as Map<String, dynamic>);
      widget.deps.snack('Готово');
    } catch (e) {
      widget.deps.snack('Ошибка: $e');
    } finally {
      if (mounted) setState(() => _predicting = false);
    }
  }

  void _usePredictedParams() {
    final p = _predictResult?['params'];
    if (p is Map) {
      final m = <String, dynamic>{};
      for (final e in p.entries) {
        m[e.key.toString()] = e.value;
      }
      setState(() => _pairParamsCtrl.text = const JsonEncoder.withIndent('  ').convert(m));
      widget.deps.snack('params_json подставлен');
    } else {
      widget.deps.snack('В ответе нет params');
    }
  }

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.all(12),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('Датасет (пары)', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
                const SizedBox(height: 8),
                KvRow(k: 'original', v: _origName),
                KvRow(k: 'target', v: _targName),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    ElevatedButton(onPressed: _adding ? null : _pickOrig, child: const Text('Выбрать original')),
                    ElevatedButton(onPressed: _adding ? null : _pickTarg, child: const Text('Выбрать target')),
                  ],
                ),
                const SizedBox(height: 12),
                SizedBox(
                  width: 220,
                  child: DropdownButtonFormField<String>(
                    value: _style,
                    items: const [
                      DropdownMenuItem(value: 'classic', child: Text('classic')),
                      DropdownMenuItem(value: 'aggressive', child: Text('aggressive')),
                      DropdownMenuItem(value: 'lofi', child: Text('lofi')),
                    ],
                    onChanged: _adding ? null : (v) => setState(() => _style = v ?? 'classic'),
                    decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Метка стиля'),
                  ),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: _pairParamsCtrl,
                  maxLines: 6,
                  decoration: const InputDecoration(
                    border: OutlineInputBorder(),
                    labelText: 'params_json (опционально)',
                  ),
                ),
                const SizedBox(height: 10),
                ElevatedButton(onPressed: _adding ? null : _addPair, child: const Text('Добавить пару')),
                if (_adding) ...[
                  const SizedBox(height: 10),
                  const LinearProgressIndicator(),
                ],
                if (_msg.isNotEmpty) ...[
                  const SizedBox(height: 10),
                  SelectableText(_msg),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('Обучение', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    SizedBox(
                      width: 140,
                      child: TextField(
                        controller: _epochsCtrl,
                        keyboardType: TextInputType.number,
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'epochs'),
                      ),
                    ),
                    SizedBox(
                      width: 160,
                      child: TextField(
                        controller: _lrCtrl,
                        keyboardType: const TextInputType.numberWithOptions(decimal: true),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'lr'),
                      ),
                    ),
                    SizedBox(
                      width: 160,
                      child: TextField(
                        controller: _batchCtrl,
                        keyboardType: TextInputType.number,
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'batch_size'),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    ElevatedButton(onPressed: _training ? null : _trainModel, child: const Text('Обучить / продолжить')),
                    OutlinedButton(onPressed: _refreshStatus, child: const Text('Обновить статус')),
                  ],
                ),
                if (_training) ...[
                  const SizedBox(height: 10),
                  const LinearProgressIndicator(),
                ],
                const SizedBox(height: 12),
                if (_status != null) ...[
                  const Text('Статус', style: TextStyle(fontWeight: FontWeight.w700)),
                  const SizedBox(height: 6),
                  SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: SelectableText(const JsonEncoder.withIndent('  ').convert(_status)),
                  ),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('Предсказание параметров', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
                const SizedBox(height: 8),
                KvRow(k: 'файл', v: _predictName),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    ElevatedButton(onPressed: _predicting ? null : _pickPredict, child: const Text('Выбрать файл')),
                    ElevatedButton(onPressed: _predicting ? null : _predict, child: const Text('Предсказать')),
                    OutlinedButton(onPressed: _predictResult != null ? _usePredictedParams : null, child: const Text('Подставить в params_json')),
                  ],
                ),
                if (_predicting) ...[
                  const SizedBox(height: 10),
                  const LinearProgressIndicator(),
                ],
                const SizedBox(height: 12),
                if (_predictResult != null) ...[
                  const Text('Результат', style: TextStyle(fontWeight: FontWeight.w700)),
                  const SizedBox(height: 6),
                  SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: SelectableText(const JsonEncoder.withIndent('  ').convert(_predictResult)),
                  ),
                ],
              ],
            ),
          ),
        ),
      ],
    );
  }
}