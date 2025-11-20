#!/usr/bin/env python3
"""
Простой прокси-сервер для обхода CORS с LM Studio
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.request
import urllib.parse
import json
import sys

class CORSProxyHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        """Обработка CORS preflight запросов"""
        print(f'CORS preflight: {self.path}')
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
    
    def do_GET(self):
        """Обработка GET запросов"""
        if self.path == '/health':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            response = {'status': 'ok', 'message': 'Прокси работает'}
            self.wfile.write(json.dumps(response).encode())
            return
        
        # Проксируем к LM Studio
        self.proxy_request()
    
    def do_POST(self):
        """Обработка POST запросов"""
        self.proxy_request()
    
    def proxy_request(self):
        """Проксирование запроса к Ollama"""
        try:
            # Проксируем путь как есть (Ollama ожидает /api/...)
            target_url = f'http://127.0.0.1:11434{self.path}'
            
            # Читаем тело запроса
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length) if content_length > 0 else None
            
            print(f'Проксируем {self.command} {self.path} -> {target_url}')
            if post_data:
                print(f'Тело запроса: {post_data.decode("utf-8")[:200]}...')
            
            # Создаем запрос к LM Studio
            req = urllib.request.Request(target_url, data=post_data, method=self.command)
            req.add_header('Content-Type', 'application/json')
            req.add_header('Accept', 'application/json')
            
            # Копируем важные заголовки из оригинального запроса
            for header_name in ['Authorization', 'User-Agent']:
                if header_name in self.headers:
                    req.add_header(header_name, self.headers[header_name])
            
            # Выполняем запрос
            with urllib.request.urlopen(req) as response:
                # Копируем заголовки ответа
                self.send_response(response.getcode())
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                
                # Копируем тело ответа
                self.wfile.write(response.read())
                
        except urllib.error.HTTPError as e:
            print(f'HTTP ошибка от Ollama: {e.code} - {e.reason}')
            # Читаем тело ошибки от Ollama
            error_body = e.read().decode('utf-8') if e.fp else ''
            print(f'Тело ошибки: {error_body}')
            
            self.send_response(e.code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            
            # Передаем оригинальную ошибку от Ollama
            try:
                error_data = json.loads(error_body) if error_body else {}
                self.wfile.write(json.dumps(error_data).encode())
            except:
                error_response = {
                    'error': f'HTTP {e.code}',
                    'message': e.reason,
                    'details': error_body
                }
                self.wfile.write(json.dumps(error_response).encode())
                
        except urllib.error.URLError as e:
            print(f'Ошибка подключения к Ollama: {e}')
            self.send_response(503)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            error_response = {
                'error': 'Service Unavailable',
                'message': 'Ollama недоступен',
                'details': str(e)
            }
            self.wfile.write(json.dumps(error_response).encode())
        except Exception as e:
            print(f'Ошибка прокси: {e}')
            self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            error_response = {'error': 'Internal Server Error', 'message': str(e)}
            self.wfile.write(json.dumps(error_response).encode())

def run_proxy(port=3001):
    """Запуск прокси-сервера"""
    server_address = ('', port)
    httpd = HTTPServer(server_address, CORSProxyHandler)
    print(f'Прокси-сервер запущен на http://localhost:{port}')
    print(f'Проксирует запросы к Ollama на http://127.0.0.1:11434')
    print('Нажмите Ctrl+C для остановки')
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\nОстановка прокси-сервера...')
        httpd.shutdown()

if __name__ == '__main__':
    run_proxy()
