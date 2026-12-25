Pod::Spec.new do |s|
  s.name         = 'LmcpProxy'
  s.version      = '1.0.0'
  s.summary      = 'lmcp native downloader with HTTP proxy and cancel support'
  s.homepage     = 'https://github.com/cfsend/lmcp'
  s.license      = { :type => 'MIT' }
  s.author       = { 'lmcp' => 'local' }
  s.platform     = :ios, '15.1'
  s.source       = { :path => '.' }
  s.source_files = 'LmcpProxy.{h,m}'
  s.dependency 'React-Core'
end
