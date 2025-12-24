import 'package:flutter/material.dart';

class HelpPage extends StatelessWidget {
  const HelpPage({super.key});

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.all(12),
      children: const [
        Card(
          child: Padding(
            padding: EdgeInsets.all(12),
            child: SelectableText(
              'Инструкция\n\n'
              '1) Запуск backend:\n'
              '   cd D:\\Fonkiz\\backend\n'
              '   .\\.venv\\Scripts\\Activate.ps1\n'
              '   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload\n\n'
              '2) Запуск Flutter:\n'
              '   cd D:\\Fonkiz\\fonkiz_app\n'
              '   flutter run\n\n'
              '3) Вверху приложения:\n'
              '   - Указать Backend URL\n'
              '   - Нажать "Проверить"\n\n'
              'Вкладка "Перенос бита":\n'
              '   - Пресеты можно сохранять как пользовательские\n'
              '   - key match и micro-align повышают интеграцию\n'
              '   - jobs mode включает очередь задач и прогресс, если backend поддерживает /jobs\n'
              '   - Синхро сравнение A-B позволяет быстрее оценивать разницу\n\n'
              'Важно про URL:\n'
              '   Если Flutter запущен не на том же ПК, что backend, то 127.0.0.1\n'
              '   будет ссылаться на устройство. Следует указать IP ПК в сети. Дальше впадлу)\n',
            ),
          ),
        ),
      ],
    );
  }
}