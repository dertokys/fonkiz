import 'dart:convert';
import 'dart:io';

import 'package:path_provider/path_provider.dart';

class BeatPreset {
  final String name;
  final DateTime createdAt;
  final Map<String, dynamic> data;

  BeatPreset({
    required this.name,
    required this.createdAt,
    required this.data,
  });

  Map<String, dynamic> toJson() => {
        'name': name,
        'createdAt': createdAt.toIso8601String(),
        'data': data,
      };

  static BeatPreset fromJson(Map<String, dynamic> obj) {
    return BeatPreset(
      name: (obj['name'] ?? '').toString(),
      createdAt: DateTime.tryParse((obj['createdAt'] ?? '').toString()) ?? DateTime.fromMillisecondsSinceEpoch(0),
      data: (obj['data'] is Map) ? Map<String, dynamic>.from(obj['data'] as Map) : <String, dynamic>{},
    );
  }
}

class BeatPresetStore {
  Future<File> _file() async {
    final dir = await getApplicationDocumentsDirectory();
    return File('${dir.path}/beat_presets.json');
  }

  Future<List<BeatPreset>> load() async {
    final f = await _file();
    if (!await f.exists()) return [];
    try {
      final txt = await f.readAsString();
      final obj = jsonDecode(txt);
      if (obj is! List) return [];
      return obj
          .whereType<Map>()
          .map((e) => BeatPreset.fromJson(Map<String, dynamic>.from(e)))
          .where((p) => p.name.isNotEmpty)
          .toList()
        ..sort((a, b) => b.createdAt.compareTo(a.createdAt));
    } catch (_) {
      return [];
    }
  }

  Future<List<BeatPreset>> _saveAll(List<BeatPreset> items) async {
    final f = await _file();
    final txt = const JsonEncoder.withIndent('  ').convert(items.map((e) => e.toJson()).toList());
    await f.writeAsString(txt, flush: true);
    return items;
  }

  Future<List<BeatPreset>> upsert(BeatPreset p) async {
    final items = await load();
    final out = <BeatPreset>[];
    bool replaced = false;
    for (final it in items) {
      if (it.name == p.name) {
        out.add(p);
        replaced = true;
      } else {
        out.add(it);
      }
    }
    if (!replaced) out.add(p);
    out.sort((a, b) => b.createdAt.compareTo(a.createdAt));
    return _saveAll(out);
  }

  Future<List<BeatPreset>> removeByName(String name) async {
    final items = await load();
    final out = items.where((p) => p.name != name).toList();
    return _saveAll(out);
  }
}