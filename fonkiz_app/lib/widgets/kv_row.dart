import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

class KvRow extends StatelessWidget {
  final String k;
  final String v;
  final bool copyable;

  const KvRow({super.key, required this.k, required this.v, this.copyable = false});

  Future<void> _copy(BuildContext context) async {
    await Clipboard.setData(ClipboardData(text: v));
    if (!context.mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Скопировано')));
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, c) {
        final narrow = c.maxWidth < 380;
        final keyText = Text(k, style: const TextStyle(fontWeight: FontWeight.w600));
        final valText = SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: SelectableText(v, maxLines: 1),
        );

        final child = narrow
            ? Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  keyText,
                  const SizedBox(height: 4),
                  valText,
                ],
              )
            : Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  SizedBox(width: 150, child: keyText),
                  Expanded(child: valText),
                ],
              );

        return InkWell(
          onTap: copyable ? () => _copy(context) : null,
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: 6),
            child: child,
          ),
        );
      },
    );
  }
}