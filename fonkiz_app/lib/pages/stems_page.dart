import 'dart:convert';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import '../app/app_shell.dart';
import '../widgets/kv_row.dart';
import '../widgets/track_player.dart';

class StemsPage extends StatefulWidget {
  final PageDeps deps;
  const StemsPage({super.key, required this.deps});

  @override
  State<StemsPage> createState() => _StemsPageState();
}

class _StemsPageState extends State<StemsPage> {
  PlatformFile? _file;
  bool _busy = false;

  final TextEditingController _modelCtrl = TextEditingController(text: 'htdemucs');
  final TextEditingController _deviceCtrl = TextEditingController(text: 'cuda');

  Map<String, dynamic>? _result;
  Map<String, String> _urls = {};

  @override
  void dispose() {
    _modelCtrl.dispose();
    _deviceCtrl.dispose();
    super.dispose();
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
      _file = f;
      _result = null;
      _urls = {};
    });
  }

  Future<void> _separate() async {
    final f = _file;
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
      _urls = {};
    });

    try {
      final req = http.MultipartRequest('POST', widget.deps.u('/stems/separate'));
      req.files.add(await http.MultipartFile.fromPath('file', f.path!));

      final model = _modelCtrl.text.trim();
      final device = _deviceCtrl.text.trim();
      if (model.isNotEmpty) req.fields['model'] = model;
      if (device.isNotEmpty) req.fields['device'] = device;

      final streamed = await req.send().timeout(const Duration(minutes: 120));
      final body = await streamed.stream.bytesToString();
      if (streamed.statusCode != 200) {
        throw Exception('HTTP ${streamed.statusCode}: $body');
      }

      final obj = jsonDecode(body) as Map<String, dynamic>;

      final map = <String, String>{};
      final u = obj['download_stems_urls'];
      if (u is Map) {
        for (final e in u.entries) {
          final k = e.key.toString();
          final v = e.value.toString();
          if (k.isNotEmpty && v.isNotEmpty) map[k] = v;
        }
      }

      setState(() {
        _result = obj;
        _urls = map;
      });

      widget.deps.snack('Готово');
    } catch (e) {
      widget.deps.snack('Ошибка: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  List<String> _sortedStemKeys(Iterable<String> keys) {
    const priority = <String, int>{
      'vocals': 0,
      'drums': 1,
      'bass': 2,
      'other': 3,
    };

    final list = keys.toList();
    list.sort((a, b) {
      final pa = priority[a.toLowerCase()] ?? 999;
      final pb = priority[b.toLowerCase()] ?? 999;
      if (pa != pb) return pa.compareTo(pb);
      return a.toLowerCase().compareTo(b.toLowerCase());
    });
    return list;
  }

  @override
  Widget build(BuildContext context) {
    final name = _file?.name ?? 'не выбран';

    TrackSource? src(String key) {
      final url = _urls[key];
      if (url == null || url.isEmpty) return null;
      return TrackSource.url(url);
    }

    final stemKeys = _sortedStemKeys(_urls.keys);

    return ListView(
      padding: const EdgeInsets.all(12),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('Разделение на стемы', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700)),
                const SizedBox(height: 8),
                KvRow(k: 'трек', v: name),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    ElevatedButton(onPressed: _busy ? null : _pick, child: const Text('Выбрать трек')),
                    ElevatedButton(onPressed: _busy ? null : _separate, child: const Text('Разделить')),
                  ],
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    SizedBox(
                      width: 220,
                      child: TextField(
                        controller: _modelCtrl,
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Demucs model'),
                      ),
                    ),
                    SizedBox(
                      width: 220,
                      child: TextField(
                        controller: _deviceCtrl,
                        decoration: const InputDecoration(border: OutlineInputBorder(), labelText: 'Demucs device'),
                      ),
                    ),
                  ],
                ),
                if (_busy) ...[
                  const SizedBox(height: 14),
                  const LinearProgressIndicator(),
                ],
              ],
            ),
          ),
        ),

        if (_urls.isNotEmpty) ...[
          const SizedBox(height: 12),
          Text('Стемы (${_urls.length})', style: const TextStyle(fontWeight: FontWeight.w700)),
          const SizedBox(height: 6),

          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('Ссылки', style: TextStyle(fontWeight: FontWeight.w700)),
                  const SizedBox(height: 6),
                  for (final k in stemKeys) KvRow(k: k, v: _urls[k]!, copyable: true),
                ],
              ),
            ),
          ),

          const SizedBox(height: 12),

          for (final k in stemKeys) ...[
            TrackPlayer(title: k, source: src(k)),
            const SizedBox(height: 8),
          ],
        ],

        if (_result != null) ...[
          const SizedBox(height: 12),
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
      ],
    );
  }
}