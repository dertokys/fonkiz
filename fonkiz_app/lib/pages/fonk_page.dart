import 'dart:convert';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import '../app/app_shell.dart';
import '../services/download.dart';
import '../widgets/kv_row.dart';
import '../widgets/track_player.dart';

class FonkPage extends StatefulWidget {
  final PageDeps deps;
  const FonkPage({super.key, required this.deps});

  @override
  State<FonkPage> createState() => _FonkPageState();
}

class _FonkPageState extends State<FonkPage> {
  PlatformFile? _inputFile;

  final TextEditingController _bpmCtrl = TextEditingController();
  final TextEditingController _paramsCtrl = TextEditingController();

  String _engine = 'gpu';
  String _style = 'aggressive';
  String _separate = 'on';
  String _saveStems = 'off';

  String _stt = 'auto';
  String _wordTimestamps = 'auto';
  String _language = 'ru';
  String _sttSource = 'vocals_in';

  bool _busy = false;

  Map<String, dynamic>? _result;
  String? _processedUrl;
  String? _jsonUrl;
  String? _srtUrl;

  File? _processedLocalFile;

  @override
  void dispose() {
    _bpmCtrl.dispose();
    _paramsCtrl.dispose();
    super.dispose();
  }

  Future<void> _pickInput() async {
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
      _inputFile = f;
      _result = null;
      _processedUrl = null;
      _jsonUrl = null;
      _srtUrl = null;
      _processedLocalFile = null;
    });
  }

  String _normalizedParamsJson() {
    final s = _paramsCtrl.text.trim();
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

  Future<void> _process() async {
    final f = _inputFile;
    if (f == null || f.path == null) {
      widget.deps.snack('Сначала выбери исходный трек');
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
      _processedUrl = null;
      _jsonUrl = null;
      _srtUrl = null;
      _processedLocalFile = null;
    });

    try {
      final req = http.MultipartRequest('POST', widget.deps.u('/fonk'));
      req.files.add(await http.MultipartFile.fromPath('file', f.path!));

      req.fields['engine'] = _engine;
      req.fields['style'] = _style;
      req.fields['separate'] = _separate;
      req.fields['save_stems'] = _saveStems;
      req.fields['stt'] = _stt;
      req.fields['word_timestamps'] = _wordTimestamps;
      req.fields['language'] = _language;
      req.fields['stt_source'] = _sttSource;

      final bpm = _bpmCtrl.text.trim();
      if (bpm.isNotEmpty) req.fields['bpm'] = bpm;

      final pj = _normalizedParamsJson();
      if (pj.isNotEmpty) req.fields['params_json'] = pj;

      final streamed = await req.send().timeout(const Duration(minutes: 90));
      final body = await streamed.stream.bytesToString();

      if (streamed.statusCode != 200) {
        throw Exception('HTTP ${streamed.statusCode}: $body');
      }

      final obj = jsonDecode(body) as Map<String, dynamic>;
      setState(() {
        _result = obj;
        _processedUrl = obj['download_audio_url']?.toString();
        _jsonUrl = obj['download_json_url']?.toString();
        _srtUrl = obj['download_srt_url']?.toString();
      });

      widget.deps.snack('Готово');
    } catch (e) {
      widget.deps.snack('Ошибка: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _downloadProcessed() async {
    final url = _processedUrl;
    if (url == null || url.isEmpty) {
      widget.deps.snack('Нет результата');
      return;
    }
    try {
      final f = await downloadToTemp(url, 'fonkiz_processed.wav');
      setState(() => _processedLocalFile = f);
      widget.deps.snack('Скачано локально');
    } catch (e) {
      widget.deps.snack('Не удалось скачать: $e');
    }
  }

  Widget _resultCard() {
    final r = _result;
    if (r == null) return const SizedBox.shrink();

    final engine = r['engine']?.toString() ?? '';
    final device = r['device']?.toString() ?? '';
    final bpm = r['bpm']?.toString() ?? '';
    final timings = r['timings_sec'];
    final transcript = r['transcript'];
    final errors = r['errors'];

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('Результат', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            KvRow(k: 'engine', v: engine),
            KvRow(k: 'device', v: device),
            KvRow(k: 'bpm', v: bpm),
            if (_processedUrl != null) KvRow(k: 'audio', v: _processedUrl!, copyable: true),
            if (_jsonUrl != null) KvRow(k: 'json', v: _jsonUrl!, copyable: true),
            if (_srtUrl != null) KvRow(k: 'srt', v: _srtUrl!, copyable: true),
            const SizedBox(height: 8),
            if (timings is Map) ...[
              const Text('Время (сек)', style: TextStyle(fontWeight: FontWeight.w700)),
              const SizedBox(height: 6),
              for (final e in timings.entries) KvRow(k: e.key.toString(), v: e.value.toString()),
            ],
            const SizedBox(height: 8),
            if (transcript is Map) ...[
              const Text('Текст (STT)', style: TextStyle(fontWeight: FontWeight.w700)),
              const SizedBox(height: 6),
              SelectableText(transcript['text']?.toString() ?? ''),
            ],
            const SizedBox(height: 8),
            if (errors is List && errors.isNotEmpty) ...[
              const Text('Ошибки', style: TextStyle(fontWeight: FontWeight.w700, color: Colors.red)),
              const SizedBox(height: 6),
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: SelectableText(const JsonEncoder.withIndent('  ').convert(errors)),
              ),
            ],
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final inputName = _inputFile?.name ?? 'не выбран';

    TrackSource? processedSource() {
      if (_processedLocalFile != null) return TrackSource.file(_processedLocalFile!.path);
      if (_processedUrl != null && _processedUrl!.isNotEmpty) return TrackSource.url(_processedUrl!);
      return null;
    }

    TrackSource? originalSource() {
      final p = _inputFile?.path;
      if (p == null || p.isEmpty) return null;
      return TrackSource.file(p);
    }

    return ListView(
      padding: const EdgeInsets.all(12),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                KvRow(k: 'Исходный трек', v: inputName),
                const SizedBox(height: 8),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    ElevatedButton(onPressed: _busy ? null : _pickInput, child: const Text('Выбрать трек')),
                    ElevatedButton(onPressed: _busy ? null : _process, child: const Text('Сделать фонк')),
                    OutlinedButton(
                      onPressed: (_processedUrl != null && !_busy) ? _downloadProcessed : null,
                      child: const Text('Скачать обработанный'),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    SizedBox(
                      width: 200,
                      child: DropdownButtonFormField<String>(
                        value: _engine,
                        items: const [
                          DropdownMenuItem(value: 'cpu', child: Text('CPU')),
                          DropdownMenuItem(value: 'gpu', child: Text('GPU')),
                        ],
                        onChanged: _busy ? null : (v) => setState(() => _engine = v ?? 'cpu'),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Движок'),
                      ),
                    ),
                    SizedBox(
                      width: 220,
                      child: DropdownButtonFormField<String>(
                        value: _style,
                        items: const [
                          DropdownMenuItem(value: 'classic', child: Text('classic')),
                          DropdownMenuItem(value: 'aggressive', child: Text('aggressive')),
                          DropdownMenuItem(value: 'lofi', child: Text('lofi')),
                        ],
                        onChanged: _busy ? null : (v) => setState(() => _style = v ?? 'classic'),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Стиль'),
                      ),
                    ),
                    SizedBox(
                      width: 220,
                      child: TextField(
                        controller: _bpmCtrl,
                        keyboardType: TextInputType.number,
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'BPM (опционально)'),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    SizedBox(
                      width: 220,
                      child: DropdownButtonFormField<String>(
                        value: _separate,
                        items: const [
                          DropdownMenuItem(value: 'off', child: Text('выкл')),
                          DropdownMenuItem(value: 'on', child: Text('вкл')),
                        ],
                        onChanged: _busy ? null : (v) => setState(() => _separate = v ?? 'off'),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Разделение на стемы'),
                      ),
                    ),
                    SizedBox(
                      width: 220,
                      child: DropdownButtonFormField<String>(
                        value: _saveStems,
                        items: const [
                          DropdownMenuItem(value: 'off', child: Text('выкл')),
                          DropdownMenuItem(value: 'on', child: Text('вкл')),
                        ],
                        onChanged: _busy ? null : (v) => setState(() => _saveStems = v ?? 'off'),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Сохранять стемы'),
                      ),
                    ),
                    SizedBox(
                      width: 220,
                      child: DropdownButtonFormField<String>(
                        value: _language,
                        items: const [
                          DropdownMenuItem(value: 'auto', child: Text('auto')),
                          DropdownMenuItem(value: 'ru', child: Text('ru')),
                          DropdownMenuItem(value: 'en', child: Text('en')),
                        ],
                        onChanged: _busy ? null : (v) => setState(() => _language = v ?? 'auto'),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Язык STT'),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    SizedBox(
                      width: 220,
                      child: DropdownButtonFormField<String>(
                        value: _stt,
                        items: const [
                          DropdownMenuItem(value: 'auto', child: Text('auto')),
                          DropdownMenuItem(value: 'on', child: Text('вкл')),
                          DropdownMenuItem(value: 'off', child: Text('выкл')),
                        ],
                        onChanged: _busy ? null : (v) => setState(() => _stt = v ?? 'auto'),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'STT'),
                      ),
                    ),
                    SizedBox(
                      width: 220,
                      child: DropdownButtonFormField<String>(
                        value: _wordTimestamps,
                        items: const [
                          DropdownMenuItem(value: 'auto', child: Text('auto')),
                          DropdownMenuItem(value: 'on', child: Text('вкл')),
                          DropdownMenuItem(value: 'off', child: Text('выкл')),
                        ],
                        onChanged: _busy ? null : (v) => setState(() => _wordTimestamps = v ?? 'auto'),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Тайминги слов'),
                      ),
                    ),
                    SizedBox(
                      width: 240,
                      child: DropdownButtonFormField<String>(
                        value: _sttSource,
                        items: const [
                          DropdownMenuItem(value: 'auto', child: Text('auto')),
                          DropdownMenuItem(value: 'vocals_in', child: Text('vocals_in')),
                          DropdownMenuItem(value: 'vocals_out', child: Text('vocals_out')),
                        ],
                        onChanged: _busy ? null : (v) => setState(() => _sttSource = v ?? 'auto'),
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Источник STT'),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: _paramsCtrl,
                  maxLines: 8,
                  decoration: const InputDecoration(
                    border: OutlineInputBorder(),
                    labelText: 'Переопределение параметров (JSON, опционально)',
                  ),
                ),
                const SizedBox(height: 8),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    OutlinedButton(
                      onPressed: () => setState(() => _paramsCtrl.text = ''),
                      child: const Text('Очистить параметры'),
                    ),
                  ],
                ),
                if (_busy) ...[
                  const SizedBox(height: 16),
                  const LinearProgressIndicator(),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        TrackPlayer(title: 'Оригинал', source: originalSource()),
        TrackPlayer(title: 'Обработанный', source: processedSource()),
        const SizedBox(height: 12),
        _resultCard(),
      ],
    );
  }
}