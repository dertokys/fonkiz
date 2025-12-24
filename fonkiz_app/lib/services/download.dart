import 'dart:io';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

Future<File> downloadToTemp(String url, String nameHint) async {
  final r = await http.get(Uri.parse(url)).timeout(const Duration(minutes: 10));
  if (r.statusCode != 200) {
    throw Exception('Ошибка скачивания: HTTP ${r.statusCode}');
  }
  final dir = await getTemporaryDirectory();
  final safe = nameHint.replaceAll(RegExp(r'[^a-zA-Z0-9\.\-_]+'), '_');
  final p = File('${dir.path}/$safe');
  await p.writeAsBytes(r.bodyBytes, flush: true);
  return p;
}